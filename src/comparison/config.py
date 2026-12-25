"""Compose one experiment without importing either policy implementation."""

import hashlib
import json
from pathlib import Path

import yaml

from .architecture import ExpertConfig


def read(path):
    with Path(path).open(encoding="utf8") as stream:
        return yaml.safe_load(stream)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def override(base, options, section):
    """Apply only keys defined by the selected architecture or schedule."""
    if not isinstance(options, dict):
        raise ValueError(f"{section} must be a mapping")
    unknown = options.keys() - base.keys()
    if unknown:
        raise ValueError(f"Unknown {section} options: {sorted(unknown)}")
    result = dict(base)
    for key, value in options.items():
        if isinstance(base[key], dict):
            value = override(base[key], value, f"{section}.{key}")
        if isinstance(base[key], bool) and type(value) is not bool:
            raise ValueError(f"{section}.{key} requires a YAML boolean")
        result[key] = value
    return result


def recipe_options(recipe, root="configs"):
    root = Path(root)
    requested = Path(recipe)
    source = requested if requested.is_file() else root / "train" / f"{recipe}.yaml"
    spec = read(source)
    required = {"family", "dataset", "policy", "train"}
    if not required <= spec.keys() <= required | {"expert", "model", "validation"}:
        raise ValueError("A recipe contains family, dataset, policy and train")
    family = spec["family"]
    if family not in ("w-wam", "q-vla"):
        raise ValueError(f"Unknown family {family}")
    defaults = read(root / "training.yaml")
    for section, base in (("train", "train"), ("policy", family)):
        spec[section] = override(defaults[base], spec[section], section)
    return spec


def resolve(recipe, root="configs", dataset_config=None):
    root = Path(root)
    spec = recipe_options(recipe, root)
    family = spec["family"]
    is_w = family == "w-wam"
    name = spec["dataset"]
    data = read(dataset_config or root / "data" / f"{name}.yaml")
    if data.pop("dataset", name) != name:
        raise ValueError("Dataset configuration mismatch")
    extra = data.pop(family)
    data.pop("q-vla" if is_w else "w-wam")
    data.update(extra)
    model = override(read(root / f"{family}.yaml"), spec.get("model", {}), "model")
    arch = model["architecture"]
    expert = override(read(root / "expert.yaml"), spec.get("expert", {}), "expert")
    model.update(action_head_init=expert.pop("head"), action_init_seed=expert.pop("seed"))
    ExpertConfig(**expert).validate_backbone(family, arch, spec["policy"])
    arch["action"] = expert
    state, action = data.pop("state_dim"), data.pop("action_dim")
    opts = spec["policy"]
    t = spec["train"]
    n = t["global_batch"]
    if (
        any(type(t[key]) is not int or t[key] <= 0 for key in ("micro_batch", "global_batch"))
        or n % t["micro_batch"]
    ):
        raise ValueError("Require positive global_batch divisible by micro_batch")
    if type(t["seed"]) is not int or t["seed"] < 0:
        raise ValueError("train.seed must be a nonnegative integer")
    if t["epochs"] is not None and (type(t["epochs"]) is not int or t["epochs"] < 1):
        raise ValueError("Use positive epochs or null for a fixed step budget")
    windows = data.pop("expected_windows")
    if t["epochs"] and windows:
        t["steps"] = ((windows + n - 1) // n) * t["epochs"]
    if type(t["steps"]) is not int or t["steps"] < 2:
        raise ValueError("A schedule requires at least two updates")
    if not 0 < t["warmup_ratio"] < 1 or t["save_every"] <= 0 or t["workers"] < 1:
        raise ValueError("Invalid training schedule")
    if is_w:
        arch["proprio_dim"] = state
        arch["video"]["action_dim"] = action
        expert.update(action_dim=action, cross_attention=opts["cross_attention"])
        model.update(
            variant="joint" if opts["joint"] else "uncond", initialization=opts["initialization"]
        )
        if model["initialization"] not in (
            "pretrained_random_action",
            "pretrained_interpolated_action",
        ):
            raise ValueError("Unknown action initialization")
        if opts["cross_attention"] and model["initialization"] == "pretrained_interpolated_action":
            raise ValueError("Interpolation requires an action expert without cross-attention")
        if opts["video_loss"] < 0:
            raise ValueError("video_loss must be nonnegative")
        t["loss_weights"] = {"action": 1.0, "video": opts["video_loss"]}
        if opts["joint"] and not opts["video_loss"]:
            raise ValueError("Joint requires video supervision")
        if opts["conditioning_dtype"] not in ("compute", "float32"):
            raise ValueError("Unknown context dtype")
        for key in ["scan_layers", "remat_policy", "conditioning_dtype"]:
            t[key] = opts[key]
    else:
        arch.update(
            state_dim=state,
            action_dim=action,
            action_horizon=t["horizon"],
            mot_start_layer=opts["start_layer"],
        )
        t.update({k: v for k, v in opts.items() if k != "start_layer"})
    validation = read(root / "training.yaml")["validation"]
    validation = override(validation, data.pop("validation", {}), "validation")
    t["validation"] = override(validation, spec.get("validation", {}), "validation")
    if not data["episode_split"]["validation_fraction"] and "enabled" not in spec.get("validation", {}):
        t["validation"]["enabled"] = False
    if t["validation"]["enabled"]:
        if not data["episode_split"]["validation_fraction"]:
            raise ValueError("Validation requires held-out episodes")
        if t["validation"]["aggregation"] not in ("task_mean", "global_windows"):
            raise ValueError("Unknown validation aggregation")
        if min(t["validation"][k] for k in ("every", "batch_size", "samples_per_task")) < 1:
            raise ValueError("Validation batch size, period and sample count must be positive")
    t.update(
        global_batch_size=n,
        action_horizon=t["horizon"],
        data=data,
        epoch_semantics="full_window_pass",
        input_pipeline={"workers": t["workers"], "indexed_reads": True},
    )
    return dict(family=family, dataset=name, expected_windows=windows, model=model, training=t)


def local_path(value):
    if "://" in str(value):
        raise ValueError(f"Use a local or mounted path instead of a URI: {value}")
    return Path(value).expanduser()


class Assets:
    """Local or mounted files. Range offsets are byte offsets, end exclusive."""

    def __init__(self, paths, dataset, *, checkpoint=None):
        self.verified_text = None
        root = Path(paths).resolve().parent if paths else Path.cwd()
        entries = read(paths) if paths else {}
        self.paths = {k: (root / local_path(v)).resolve() for k, v in entries.items()}
        d = self.paths.get("data_root", root / "data") / dataset
        self.paths.update(
            training_data=d / "training_data",
            normalization=d / "normalization.json",
            epoch_orders=d / "epoch_orders.json",
            text=d / "text",
            processor=self.paths.get("qwen"),
        )

        if checkpoint is not None and (checkpoint / "normalization.json").is_file():
            self.paths["normalization"] = checkpoint / "normalization.json"

    def asset_path(self, name, relative=""):
        base = self.paths[name]
        p = (base / relative).resolve()
        if not p.is_relative_to(base.resolve()):
            raise ValueError("Invalid asset path")
        return p

    def open_asset(self, name, relative=""):
        return self.asset_path(name, relative).open("rb")

    @staticmethod
    def batch_positions(size):
        import jax
        import numpy as np

        return np.arange(size).reshape(jax.process_count(), -1)[jax.process_index()]
