"""Create a separate LIBERO_CONFIG_PATH for each checkout."""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def environment_bddl(repo, src):
    from perturbation import BDDLParser, EnvironmentReplacePerturbator

    text = src.read_text()
    rules = EnvironmentReplacePerturbator(
        BDDLParser(text), str(repo / "libero_ood/ood_environment.yaml")
    )
    old = rules._extract_current_env(src.parent.name, src.stem)
    if not old or old not in text:
        raise ValueError(f"Unknown arena in {src}")
    new = "kitchen_table" if old == "living_room_table" else "living_room_table"
    text = rules._rewrite_problem_env_token(text.replace(old, new), new)
    return rules._rewrite_fixtures_type(text, new, rules.ENV_FIXTYPE[new])


def make_panel(repo, out):
    import torch
    from libero.libero.envs.env_wrapper import ControlEnv

    for suite in SUITES:
        bddls = out / "bddl_files" / (suite + "_env")
        initial = out / "init_files" / (suite + "_env")
        bddls.mkdir()
        initial.mkdir()
        files = sorted((repo / "libero/libero/bddl_files" / suite).glob("*.bddl"))
        if len(files) != 10:
            raise ValueError(f"Expected 10 tasks for {suite}")
        for src in files:
            bddl = bddls / src.name
            random.seed(42)
            bddl.write_text(environment_bddl(repo, src))
            np.random.seed(42)
            env = ControlEnv(
                bddl_file_name=str(bddl),
                use_camera_obs=False,
                has_offscreen_renderer=False,
                hard_reset=False,
            )
            try:
                states = []
                for trial in range(50):
                    env.seed(42 + trial)
                    env.reset()
                    states.append(env.get_sim_state())
                torch.save(np.stack(states), initial / (src.stem + ".pruned_init"))
            finally:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--pro-data", type=Path, help="Extracted PRO bddl_files/ and init_files/")
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.output.resolve()
    root = repo / "libero/libero"
    assets = args.assets.resolve() if args.assets else root / "assets"
    if not (root / "benchmark").is_dir() or not assets.is_dir():
        parser.error("Check the LIBERO checkout and --assets")
    pro = (repo / "libero_ood/ood_environment.yaml").is_file()
    if pro != bool(args.pro_data):
        parser.error("Use --pro-data only with the PRO checkout and always supply it for PRO")
    out.mkdir(parents=True)
    (out / "datasets").mkdir()
    if pro:
        for d in ("bddl_files", "init_files"):
            (out / d).mkdir()
            for suite in SUITES:
                for variant in ("object", "swap", "lan", "task"):
                    src = args.pro_data.resolve() / d / (suite + "_" + variant)
                    if not src.is_dir():
                        raise FileNotFoundError(src)
                    (out / d / src.name).symlink_to(src, target_is_directory=True)
    panel = out if pro else root
    paths = dict(
        benchmark_root=root,
        assets=assets,
        datasets=out / "datasets",
        bddl_files=panel / "bddl_files",
        init_states=panel / "init_files",
    )
    (out / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
    if pro:
        os.environ["LIBERO_CONFIG_PATH"] = str(out)
        sys.path.insert(0, str(repo))
        make_panel(repo, out)


if __name__ == "__main__":
    main()
