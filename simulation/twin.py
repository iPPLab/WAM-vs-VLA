import importlib
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from twin_seeds import SeedSearch

from comparison.data.canvas import compose_robotwin_deployment_canvas


def task_arguments(root, sim, task):
    root = Path(root)
    args = yaml.safe_load((root / "task_config" / (sim["task_config"] + ".yml")).read_text())
    embeddings = yaml.safe_load((root / "task_config/_embodiment_config.yml").read_text())
    cameras = yaml.safe_load((root / "task_config/_camera_config.yml").read_text())
    embodiment = args["embodiment"]
    if len(embodiment) not in (1, 3):
        raise ValueError("unsupported RoboTwin embodiment")
    left = embeddings[embodiment[0]]["file_path"]
    right = embeddings[embodiment[0] if len(embodiment) == 1 else embodiment[1]]["file_path"]
    args.update(left_robot_file=left, right_robot_file=right, dual_arm_embodied=len(embodiment) == 1)
    if len(embodiment) == 3:
        args["embodiment_dis"] = embodiment[2]
    args["left_embodiment_config"] = yaml.safe_load((root / left / "config.yml").read_text())
    args["right_embodiment_config"] = yaml.safe_load((root / right / "config.yml").read_text())
    camera = cameras[args["camera"]["head_camera_type"]]
    args.update(
        task_name=task,
        task_config=sim["task_config"],
        policy_name="comparison",
        ckpt_setting="independent-evaluation",
        eval_mode=True,
        render_freq=0,
        head_camera_h=camera["h"],
        head_camera_w=camera["w"],
        eval_video_log=False,
    )
    return args


def prepare_root(root):
    root = Path(root)
    os.chdir(root)
    for path in reversed([root, root / "policy", root / "script", root / "description/utils"]):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def isolate_clutter(env):
    """RoboTwin offsets mutable default bounds in place on each setup."""
    import copy
    import inspect

    orig = env.get_cluttered_table
    signature = inspect.signature(orig)

    def clutter(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        for key in ("xlim", "ylim", "zlim"):
            bound.arguments[key] = copy.deepcopy(bound.arguments[key])
        return orig(*bound.args, **bound.kwargs)

    env.get_cluttered_table = clutter


def failed_grasp(exc, env):
    """Recognize two invalid expert plans in the pinned RoboTwin release."""
    import linecache

    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    frame = tb.tb_frame
    if frame.f_code is not env.play_once.__code__ or frame.f_locals.get("self") is not env:
        return False
    line = linecache.getline(frame.f_code.co_filename, tb.tb_lineno).strip()
    if isinstance(exc, IndexError) and env.plan_success is False:
        for arm, sign in (("left_action", "-"), ("right_action", "+")):
            if line in {f"{arm}[1][{i}].target_pose[2] {sign}= delta_dis" for i in (0, 1)}:
                action = frame.f_locals.get(arm)
                return isinstance(action, tuple) and action == (None, [])
    if (
        isinstance(exc, TypeError)
        and str(exc) == "'NoneType' object is not subscriptable"
        and line.startswith("self.get_grasp_pose(self.alarm,")
        and ")[:3]" in line
    ):
        contact = np.asarray(env.alarm.get_contact_point(0, "matrix"))
        return contact.shape == (4, 4) and np.isfinite(contact).all()
    return False


def screen(env, args, seed, unstable):
    """Run the expert and rebuild the same scene before admitting the policy."""
    try:
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, eval_video_save_dir=None, **args)
        try:
            info = env.play_once()
        except (IndexError, TypeError) as exc:
            if failed_grasp(exc, env):
                return None, "expert grasp failed"
            raise
        if not (env.plan_success and env.check_success()):
            return None, "expert did not solve scene"
    except unstable:
        return None, "unstable expert scene"
    except AssertionError as exc:
        if "target_pose cannot be None" not in str(exc):
            raise
        return None, "expert missing target pose"
    finally:
        env.close_env()
    try:
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    except unstable:
        env.close_env()
        return None, "unstable policy setup"
    except AssertionError as exc:
        env.close_env()
        if "target_pose cannot be None" not in str(exc):
            raise
        return None, "missing target pose during policy setup"
    return info, None


def rollout(env, infer, cfg, task, cur):
    env.set_instruction(instruction=cur.instruction)
    plan = deque()
    while env.take_action_cnt < env.step_lim and not env.eval_success:
        if not plan:
            obs = env.get_obs()
            names = ("head_camera", "left_camera", "right_camera")
            images = [Image.fromarray(obs["observation"][k]["rgb"]) for k in names]
            chunk = np.asarray(
                infer(
                    compose_robotwin_deployment_canvas(images),
                    np.asarray(obs["joint_action"]["vector"], np.float32),
                    cur.instruction,
                ),
                np.float32,
            )
            if chunk.shape != (cfg["horizon"], 14) or not np.isfinite(chunk).all():
                raise ValueError("Invalid RoboTwin action chunk")
            plan.extend(chunk[: cfg["execute"]])
        env.take_action(plan.popleft(), action_type="qpos")
    return dict(
        task=task,
        seed=cur.seed,
        trial=cur.trial,
        instruction=cur.instruction,
        steps=int(env.take_action_cnt),
        group=cfg["task_config"],
        success=bool(env.eval_success),
    )


def evaluate(cfg, infer, root, search=None):
    prepare_root(root)
    from envs.utils.create_actor import UnStableError
    from generate_episode_instructions import generate_episode_descriptions

    search = search or SeedSearch(cfg)
    while search.task is not None:
        task = search.task
        factory = getattr(importlib.import_module("envs." + task), task)
        env = factory()
        isolate_clutter(env)
        while search.task == task:
            cur = search.cursor
            if cur.seed >= search.stop:
                raise RuntimeError(
                    f"{task}: insufficient valid scenes after {cur.seed - search.start} seeds"
                )
            for attempt in range(cfg["retries"] + 1):
                try:
                    args = task_arguments(root, cfg, task)
                    info, rejected = screen(env, args, cur.seed, UnStableError)
                    if rejected:
                        if cur.instruction is not None:
                            raise RuntimeError(
                                f"{task} seed {cur.seed} was already accepted: {rejected}"
                            )
                        search.record(rejected=rejected)
                        break
                    try:
                        if cur.instruction is None:
                            descriptions = generate_episode_descriptions(
                                task, [info["info"]], search.quota
                            )
                            language = str(np.random.choice(descriptions[0][cfg["instruction_type"]]))
                            if not language.strip() or "{" in language:
                                raise ValueError("Empty or unresolved RoboTwin instruction")
                            search.record(instruction=language)
                        row = rollout(env, infer, cfg, task, cur)
                    finally:
                        env.close_env(clear_cache=(cur.trial + 2) % cfg["clear_cache_freq"] == 0)
                except Exception as exc:
                    if attempt == cfg["retries"]:
                        raise
                    print(f"Retrying {task} seed {cur.seed} after {exc!r}", file=sys.stderr, flush=True)
                    env = factory()
                    isolate_clutter(env)
                    continue
                yield row
                search.finish(row)
                break
