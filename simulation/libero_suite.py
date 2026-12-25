"""Shared LIBERO image/state/action conventions, without simulator imports."""

import math

import numpy as np
from PIL import Image


def center_crop_resize(image, width, height):
    pil = Image.fromarray(image)
    w, h = pil.size
    scale = max(width / w, height / h)
    resized = pil.resize((round(w * scale), round(h * scale)), resample=Image.Resampling.BILINEAR)
    rw, rh = resized.size
    left, top = max((rw - width) // 2, 0), max((rh - height) // 2, 0)
    return np.asarray(resized.crop((left, top, left + width, top + height)), dtype=np.uint8)


def compose_canvas(images):
    if len(images) != 2:
        raise ValueError("LIBERO requires agentview then eye-in-hand")
    h, w = 224, 224
    tiles = []
    for image in images:
        image = np.asarray(image)
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[-1] != 3
            or min(image.shape[:2]) == 0
        ):
            raise ValueError("expected nonempty RGB uint8 camera arrays")
        rotated = np.ascontiguousarray(image[::-1, ::-1])
        tiles.append(center_crop_resize(rotated, w, h))
    return np.concatenate(tiles, axis=1)


def quat2axisangle(quat):
    quat = np.asarray(quat).copy()
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("quaternion must be finite XYZW")
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def extract_state(obs):
    pos, fingers = np.asarray(obs["robot0_eef_pos"]), np.asarray(obs["robot0_gripper_qpos"])
    if pos.shape != (3,) or fingers.shape != (2,):
        raise ValueError("LIBERO state requires EEF position[3] and finger qpos[2]")
    state = np.concatenate((pos, quat2axisangle(obs["robot0_eef_quat"]), fingers)).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError("nonfinite LIBERO state")
    return state


def environment_actions(denormalized, *, binarize):
    action = np.asarray(denormalized, np.float32).copy()
    if action.ndim != 2 or action.shape[1] != 7 or not np.isfinite(action).all():
        raise ValueError("expected finite [horizon,7] action chunk")
    action[..., -1] = action[..., -1] * 2 - 1
    action[..., -1] *= -1.0
    if binarize:
        action[..., -1] = np.sign(action[..., -1])
    return action


def evaluate(cfg, infer):
    import json
    import random
    from collections import deque
    from pathlib import Path

    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import get_problem_info

    plus = cfg["benchmark"] == "libero-plus"
    if plus:
        labels = json.loads(Path(benchmark.__file__).with_name("task_classification.json").read_text())
        categories = {k: {r["name"]: r["category"] for r in v} for k, v in labels.items()}
    for perturbation in cfg["perturbations"]:
        for suite_name, limit in cfg["limits"].items():
            name = suite_name + ("_" + perturbation if perturbation else "")
            suite = benchmark.get_benchmark_dict()[name](task_order_index=0)
            for index in range(suite.n_tasks):
                task = suite.get_task(index)
                states = suite.get_task_init_states(index)
                bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                instruction = task.language
                if cfg["benchmark"] != "libero":
                    source = str(bddl)
                    if plus and "_view_" in source and "_initstate_" in source:
                        source = source.split("_view_")[0] + ".bddl"
                    instruction = get_problem_info(source)["language_instruction"]
                group = categories[suite_name][task.name] if plus else perturbation or suite_name
                for trial in range(cfg["trials"]):
                    seed = cfg["seed"]
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    env = OffScreenRenderEnv(
                        bddl_file_name=str(bddl),
                        camera_heights=cfg["render_size"],
                        camera_widths=cfg["render_size"],
                    )
                    try:
                        env.seed(seed)
                        env.reset()
                        obs = env.set_init_state(states[trial])
                        for _ in range(cfg["wait"]):
                            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                        plan = deque()
                        for step in range(1, limit + 1):
                            if not plan:
                                images = [
                                    obs[k] for k in ("agentview_image", "robot0_eye_in_hand_image")
                                ]
                                chunk = infer(compose_canvas(images), extract_state(obs), instruction)
                                plan.extend(environment_actions(chunk, binarize=True)[: cfg["execute"]])
                            obs, _, done, _ = env.step(plan.popleft().tolist())
                            if done:
                                break
                    finally:
                        env.close()
                    yield dict(
                        suite=name,
                        task=task.name,
                        index=index,
                        trial=trial,
                        seed=seed,
                        group=group,
                        steps=step,
                        success=bool(done),
                    )
