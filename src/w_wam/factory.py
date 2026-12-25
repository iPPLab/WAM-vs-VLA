from dataclasses import fields

import jax.numpy as jnp
from flax import nnx

from .config import (
    ActionDiTConfig,
    LossConfig,
    ModelConfig,
    SchedulerConfig,
    VideoDiTConfig,
)
from .models.w_wam import WWAM


def model_config(config):
    options = config["model"]
    architecture = options["architecture"]

    def typed(cls, values):
        values = dict(values)
        allowed = {f.name for f in fields(cls) if f.init}
        if set(values) - allowed:
            raise ValueError(f"unknown {cls.__name__} fields: {set(values) - allowed}")
        if "patch_size" in values:
            values["patch_size"] = tuple(values["patch_size"])
        return cls(**values)

    video, action = (
        typed(VideoDiTConfig, architecture["video"]),
        typed(ActionDiTConfig, architecture["action"]),
    )
    if type(architecture["action"].get("cross_attention")) is not bool:
        raise ValueError("action.cross_attention must be an explicit boolean")
    if action.cross_attention and options["initialization"] == "pretrained_interpolated_action":
        raise ValueError("pretrained_interpolated_action requires action.cross_attention=false")
    if video.text_dim != action.text_dim:
        raise ValueError("incompatible text dimensions")
    sched = options["scheduler"]
    loss = config["training"]["loss_weights"]
    return ModelConfig(
        variant=options.get("variant", "uncond"),
        tokenizer_max_len=options.get("tokenizer_max_len", 128),
        proprio_dim=architecture["proprio_dim"],
        video_dit_config=video,
        action_dit_config=action,
        video_scheduler=SchedulerConfig(sched["video_train_shift"], sched["video_infer_shift"], 1000),
        action_scheduler=SchedulerConfig(
            sched["action_train_shift"], sched["action_infer_shift"], 1000
        ),
        loss=LossConfig(loss["video"], loss["action"]),
    )


def inference_video_frames(config):
    if model_config(config).variant != "joint":
        return None
    offsets = config["training"]["data"]["observation_offsets"]
    frames = len(offsets)
    if frames <= 1 or (frames - 1) % 4:
        raise ValueError("joint requires training observation_offsets with 4k+1 frames, k>=1")
    return frames


def build_model(config, *, abstract=False):
    c = model_config(config)
    if c.variant == "joint":
        inference_video_frames(config)
    options = config["training"]
    dtype = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}[options["compute_dtype"]]

    def create():
        return WWAM(
            c,
            rngs=nnx.Rngs(0),
            dtype=dtype,
            param_dtype=jnp.float32,
            scan_layers=options.get("scan_layers", False),
            remat_policy=options.get("remat_policy", "full"),
        )

    return nnx.eval_shape(create) if abstract else create()


def split_model(config):
    model = build_model(config, abstract=True)
    graph, state = nnx.split(model)
    return (graph, state, nnx.to_pure_dict(state))


def merge_model(graph, template, params):
    import copy

    state = copy.deepcopy(template)
    nnx.replace_by_pure_dict(state, params)
    return nnx.merge(graph, state)
