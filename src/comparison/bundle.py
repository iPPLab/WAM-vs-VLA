"""Portable inference files shared by training, single predictions and serving."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import yaml

from .config import Assets, digest, read, resolve


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_processor(source, checksums):
    for name, expected in checksums.items():
        if Path(name).name != name or not (source / name).is_file():
            raise FileNotFoundError(f"Missing Qwen processor file: {source / name}")
        if sha256(source / name) != expected:
            raise ValueError(f"Wrong Qwen processor file: {name}")


def check_processor(folder, meta):
    source = folder.parent / "shared" / "qwen"
    if not source.exists():
        raise FileNotFoundError(f"Run compare prepare-processor --checkpoint {folder}")
    _verify_processor(source, meta["processor_sha256"])
    return source


def prepare_processor(folder):
    """Reproduce the four Q-VLA inference files from a pinned Qwen release."""
    meta = json.loads((folder / "metadata.json").read_text())
    checksums = meta.get("processor_sha256")
    if not checksums:
        raise ValueError("Expected a Q-VLA release checkpoint with processor checksums")
    target = folder.parent / "shared" / "qwen"
    if target.exists():
        _verify_processor(target, checksums)
        print(f"Reusing verified processor in {target}")
        return

    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        src = snapshot_download(
            "Qwen/Qwen3-VL-8B-Instruct",
            revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
            local_dir=Path(tmp) / "source",
            allow_patterns=[
                "config.json",
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.json",
            ],
        )
        processor = AutoProcessor.from_pretrained(src, local_files_only=True)
        export = Path(tmp) / "qwen"
        processor.save_pretrained(export)
        _verify_processor(export, checksums)
        export.rename(target)
    print(f"Verified Qwen processor in {target}")


def save_metadata(folder, config, step, recipe, dataset, normalization, *, text_source=None):
    """Publish the completion marker only after the restore inputs are in place."""
    if resolve(recipe, dataset_config=dataset) != config:
        raise ValueError("Recipe or dataset changed during training")
    if sha256(normalization) != config["training"]["data"]["stats_sha256"]:
        raise ValueError("Normalization differs from the training snapshot")
    for path, name in ((recipe, "recipe.yaml"), (dataset, "dataset.yaml")):
        (folder / name).write_text(yaml.safe_dump(read(path), sort_keys=False))
    if normalization.resolve() != (folder / "normalization.json").resolve():
        shutil.copyfile(normalization, folder / "normalization.json")
    metadata = dict(step=step, config=digest(config))
    manifest = folder / "params" / "manifest.ocdbt"
    if manifest.exists():
        metadata["params_manifest_sha256"] = sha256(manifest)
    if text_source is not None:
        metadata["text_source"] = text_source
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def verify(folder, *, paths=None):
    """Verify a release snapshot without initializing JAX or loading a policy."""
    files = json.loads((folder / "checksums.json").read_text())
    required = {"normalization.json", "metadata.json", "dataset.yaml", "recipe.yaml"}
    if not required.issubset(files) or not any(k.startswith("params/") for k in files):
        raise ValueError("Incomplete checkpoint manifest")
    for name, expected in files.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid checkpoint entry: {name}")
        if sha256(folder / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    actual = {str(p.relative_to(folder)) for p in (folder / "params").rglob("*") if p.is_file()}
    if actual != {k for k in files if k.startswith("params/")}:
        raise ValueError("Checkpoint parameter inventory mismatch")
    cfg = resolve(folder / "recipe.yaml", dataset_config=folder / "dataset.yaml")
    meta = json.loads((folder / "metadata.json").read_text())
    if meta.get("processor_sha256"):
        check_processor(folder, meta)
    if paths is not None and cfg["family"] == "w-wam":
        from w_wam.text_encoder import text_source

        assets = Assets(paths, cfg["dataset"]).paths
        expected = meta["inference_assets"]
        if sha256(assets["vae"]) not in expected["vae_sha256"]:
            raise ValueError("Unexpected VAE. Check the revision in docs/checkpoints.md")
        source = text_source(assets["umt5"])
        if (
            source["tokenizer"] != expected["tokenizer"]
            or source["weights"] not in expected["encoders"]
        ):
            raise ValueError("Unexpected UMT5 weights or tokenizer. Check docs/checkpoints.md")
        print("Verified VAE, UMT5 and tokenizer")
    if (
        meta["config"] != digest(cfg)
        or files["normalization.json"] != cfg["training"]["data"]["stats_sha256"]
    ):
        raise ValueError("Config or normalization mismatch")
    if meta.get("params_manifest_sha256") != files.get("params/manifest.ocdbt"):
        raise ValueError("Wrong parameter manifest")
    print(f"Verified {len(files)} files, {cfg['family']} on {cfg['dataset']}, step {meta['step']}")
