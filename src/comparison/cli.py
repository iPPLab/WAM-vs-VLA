"""Training and policy serving for the controlled comparison."""

import argparse
import os
import shutil
from pathlib import Path

import yaml

from .config import Assets, local_path, read, recipe_options, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Print the available training recipes")
    processor = commands.add_parser(
        "prepare-processor", help="Fetch only the Qwen processing files for Q-VLA inference"
    )
    processor.add_argument("--checkpoint", type=local_path, required=True)
    checks = commands.add_parser("verify", help="Verify the release and optional external assets")
    checks.add_argument("--checkpoint", type=local_path, required=True)
    checks.add_argument("--paths", type=Path, help="Also verify the shared W-WAM VAE and UMT5")
    inference = ("serve", "predict")
    for name in ("init", "show", "prepare", "cache-text", "check", "train", *inference):
        cmd = commands.add_parser(name)
        cmd.add_argument(
            "recipe",
            nargs="?" if name in inference else None,
            help="Recipe name or path to a recipe YAML file",
        )
        if name == "init":
            cmd.add_argument("directory", type=Path)
            continue
        cmd.add_argument(
            "--dataset-config",
            type=Path,
            help="Data template for prepare, generated dataset.yaml for training and serving. show accepts either.",
        )
        if name == "show":
            continue
        cmd.add_argument("--paths", type=Path, required=name not in inference)
        if name == "prepare":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--index", type=Path)
            source.add_argument("--twp", type=Path, help="Existing unmixed TWP4 dataset directory")
            cmd.add_argument(
                "--extra-index", type=Path, help="Augmentation candidates for a mixed dataset"
            )
        if name in ("cache-text", "train", "check"):
            cmd.add_argument(
                "--device",
                choices=("cpu", "cuda", "auto"),
                default="auto",
                help="Device to use if W-WAM training text needs encoding",
            )
        if name == "train":
            cmd.add_argument("--run", required=True, type=Path)
            cmd.add_argument("--distributed", action="store_true")
            cmd.add_argument(
                "--stop-after", type=int, help="Limit updates without changing the LR schedule"
            )
        if name in inference:
            cmd.add_argument("--checkpoint", type=local_path, required=True)
            cmd.add_argument("--protocol", type=local_path, required=True)
        if name == "predict":
            cmd.add_argument(
                "--input", action="append", type=local_path, help="Observation NPZ, repeatable"
            )
            cmd.add_argument("--output", type=local_path, help="Save the last action chunk as .npy")
            cmd.add_argument("--warmup", type=int, default=0)
            cmd.add_argument("--repeat", type=int, default=1)
        if name == "serve":
            cmd.add_argument("--port", type=int, default=8000)
    a = parser.parse_args()
    root = Path("configs")
    if not (root / "train").is_dir():
        parser.error("Run compare from the repository root containing configs/train/")
    if a.command == "list":
        for path in sorted((root / "train").glob("*.yaml")):
            print(path.stem)
        return
    if a.command == "init":
        options = recipe_options(a.recipe)
        options.setdefault("expert", {})
        options.setdefault("model", {})
        options.setdefault("validation", {})
        a.directory.mkdir(parents=True, exist_ok=False)
        (a.directory / "train.yaml").write_text(
            "# See configs/training.yaml for field definitions. Batch sizes span the full mesh.\n"
            "# expert overrides configs/expert.yaml. model overrides the backbone YAML.\n"
            "# validation changes held-out loss reporting. Edit the split in data.yaml before prepare.\n"
            + yaml.safe_dump(options, sort_keys=False)
        )
        shutil.copyfile(root / "paths.example.yaml", a.directory / "paths.yaml")
        shutil.copyfile(root / "data" / (options["dataset"] + ".yaml"), a.directory / "data.yaml")
        return
    if a.command == "prepare-processor":
        from .bundle import prepare_processor

        return prepare_processor(a.checkpoint)
    if a.command == "verify":
        from .bundle import verify

        return verify(a.checkpoint, paths=a.paths)
    checkpoint = getattr(a, "checkpoint", None)
    if checkpoint is not None:
        if a.recipe is None:
            a.recipe = checkpoint / "recipe.yaml"
        if a.dataset_config is None and (checkpoint / "dataset.yaml").is_file():
            a.dataset_config = checkpoint / "dataset.yaml"
    if a.command not in ("show", "prepare") and a.dataset_config is None:
        name = recipe_options(a.recipe)["dataset"]
        a.dataset_config = Assets(a.paths, name).paths["training_data"].parent / "dataset.yaml"
    cfg = resolve(a.recipe, dataset_config=a.dataset_config)
    if a.command == "show":
        print(yaml.safe_dump(cfg, sort_keys=False))
        return
    assets = Assets(a.paths, cfg["dataset"], checkpoint=checkpoint)
    if cfg["family"] == "w-wam" and a.command in ("check", "train", "cache-text"):
        from w_wam.text_encoder import cache

        cache(assets, a.device, cfg["model"]["tokenizer_max_len"])
    if a.command == "prepare":
        from .data.pack import prepare, prepare_twp

        template = a.dataset_config or root / "data" / (cfg["dataset"] + ".yaml")
        if a.twp:
            if a.extra_index:
                parser.error("--extra-index requires --index")
            prepare_twp(a.twp, assets, cfg, read(template))
        else:
            prepare(a.index, assets, cfg, read(template), a.extra_index)
    elif a.command == "cache-text":
        if cfg["family"] != "w-wam":
            parser.error("Only W-WAM uses the UMT5 text table")
    elif a.command == "train":
        if a.stop_after is not None and not 1 <= a.stop_after <= cfg["training"]["steps"]:
            parser.error("--stop-after must be between 1 and the configured update count")
        if a.distributed:
            import jax

            keys = ("JAX_COORDINATOR_ADDRESS", "JAX_PROCESS_COUNT", "JAX_PROCESS_INDEX")
            if all(k in os.environ for k in keys):
                address, count, rank = (os.environ[k] for k in keys)
                jax.distributed.initialize(
                    coordinator_address=address, num_processes=int(count), process_id=int(rank)
                )
            else:
                jax.distributed.initialize()
        from .runtime import train

        recipe = Path(a.recipe)
        if not recipe.is_file():
            recipe = root / "train" / f"{a.recipe}.yaml"
        train(
            cfg,
            assets,
            assets.paths["output"] / a.run,
            recipe=recipe,
            dataset=a.dataset_config,
            stop_after=a.stop_after,
        )
    elif a.command == "check":
        from .runtime import backend

        net = backend(cfg)
        reader = net.dataset(assets)
        try:
            if cfg["expected_windows"] and reader.dataset.total != cfg["expected_windows"]:
                raise ValueError("Unexpected training window count")
            t = cfg["training"]
            sampler = reader.epoch_sampler
            for i in range((t["steps"] - 1) // sampler.steps_per_epoch + 1):
                sampler.permutation(i)
            if t["validation"]["enabled"]:
                from .validation import panel

                tasks = panel(reader, t["validation"])
                print(sum(map(len, tasks.values())), "validation windows across", len(tasks), "tasks")
            t["micro_batch"] = 1
            batch = net.batch(reader, assets, 0, 0)
            print(reader.dataset.total, "windows,", sampler.steps_per_epoch, "updates/epoch")
            print({k: v.shape for k, v in batch.items()})
        finally:
            reader.close()
    elif a.command == "predict":
        from .predict import predict

        predict(cfg, assets, a)
    elif a.command == "serve":
        from .serve import serve

        serve(cfg, assets, a.checkpoint, a.protocol, a.port)


if __name__ == "__main__":
    main()
