"""DreamFree Kitchen-24, one uninterrupted RNG stream per task."""

import hashlib
import importlib.util
import os
import pickle
import random
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from comparison.data.canvas import compose_robocasa_canvas


def evaluate(cfg, infer, root, helper):
    with TemporaryDirectory() as folder:
        controller = Path(folder) / "controller.pkl"
        controller.write_bytes(pickle.dumps(cfg["controller"], protocol=4))
        yield from _trials(cfg, infer, root, helper, controller)


def _trials(cfg, infer, root, helper, controller):
    os.environ["DETERMINISTIC"] = "True"
    for path, key in [(helper, "reference_helper_sha256"), (controller, "controller_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg[key]:
            raise ValueError(f"{path.name} differs from {key}")
    spec = importlib.util.spec_from_file_location("kitchen_reference", helper)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.ensure_robocasa_import(str(root), project_root=root)
    ref.install_robosuite_offscreen_context_guard()
    pairs = cfg["layout_style_pairs"]
    for task in cfg["tasks"]:
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        ev = SimpleNamespace(
            task_name=task,
            robots="PandaMobile",
            controllers="OSC_POSE",
            controller_configs_path=str(controller),
            env_img_res=224,
            obj_instance_split=cfg["obj_instance_split"],
            randomize_cameras=False,
            layout_and_style_ids=pairs,
        )
        for i in range(len(pairs) * cfg["trials_per_style"]):
            seed = cfg["seed"] * i * 256
            scene = i // cfg["trials_per_style"]
            ev.layout_and_style_ids = [pairs[scene]]
            env, _ = ref.create_robocasa_env(ev, project_root=root, seed=seed, episode_idx=i)
            try:
                obs, _, _ = ref.reset_and_warm_up_robocasa_env(
                    env,
                    task_name=task,
                    num_steps_wait=cfg["wait"],
                    max_reset_attempts=5,
                    episode_idx=i,
                    seed=seed,
                    validation_enabled=True,
                )
                instruction = str(env.get_ep_meta()["lang"])
                plan = deque()
                for step in range(1, ref.get_task_max_steps(task) + 1):
                    if not plan:
                        views = ref.prepare_robocasa_observation(obs, flip_images=True)
                        canvas = compose_robocasa_canvas(
                            [views[k] for k in ("wrist", "agentview_left", "agentview_right")]
                        )
                        plan.extend(
                            infer(canvas, ref.extract_robocasa_state(obs), instruction)[
                                : cfg["execute"]
                            ]
                        )
                    obs, _, done, _ = env.step(ref.pad_action_for_env(plan.popleft(), env))
                    success = bool(env._check_success())
                    if success or done:
                        break
            finally:
                env.close()
            yield dict(
                task=task,
                trial=i,
                seed=seed,
                scene=pairs[scene],
                steps=step,
                success=success,
                group="seen" if scene < cfg["seen_styles"] else "unseen",
            )
