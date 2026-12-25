from pathlib import Path

import numpy as np
from flax import nnx

from .factory import build_model
from .weight_mapping import from_torch_layout, jax_to_torch_key


def map_tower(module, tensors, tower):
    state = nnx.state(module, nnx.Param)
    entries, used = ([], set())
    for path, variable in nnx.to_flat_state(state):
        key = ".".join(map(str, path))
        source = jax_to_torch_key(key, tower)
        used.add(source)
        value = tensors[source]
        if hasattr(value, "detach"):
            value = value.detach().cpu().float().numpy()
        value = from_torch_layout(key, value).astype(np.float32)
        if value.shape != variable.shape or not np.isfinite(value).all():
            raise ValueError(f"invalid {tower}.{source}: {value.shape} != {variable.shape}")
        entries.append((path, variable.replace(value)))
    if used != set(tensors):
        raise ValueError(f"{tower} unexpected tensors: {set(tensors) - used}")
    return nnx.to_pure_dict(nnx.from_flat_state(entries))


def prepare(config, sources):
    import copy
    from types import SimpleNamespace

    from comparison.initialize import initialize_expert

    options = config["model"]
    arch = options["architecture"]
    unscanned = copy.deepcopy(config)
    unscanned["training"]["scan_layers"] = False
    shape_model = build_model(unscanned, abstract=True)
    mode = options["initialization"]
    action = SimpleNamespace(**arch["action"])
    action_tensors, state = initialize_expert(
        action,
        action.action_dim,
        action.cross_attention,
        arch["proprio_dim"],
        arch["video"]["text_dim"],
        options["action_init_seed"],
        options["action_head_init"],
    )
    result = {
        "mot": {"action": map_tower(shape_model.mot.action, action_tensors, "action")},
        "proprio_encoder": {
            "kernel": state["weight"].numpy().T.copy(),
            "bias": state["bias"].numpy().copy(),
        },
    }
    del action_tensors
    from safetensors import safe_open

    directory = Path(sources["wan"])
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no original Wan safetensors in {directory}")
    tensors = {}
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                canonical = canonical_video_key(key)
                if canonical in tensors:
                    raise ValueError(f"duplicate source tensor {canonical}")
                tensors[canonical] = f.get_tensor(key)
    result["mot"]["video"] = map_tower(shape_model.mot.video, tensors, "video")
    if mode == "pretrained_interpolated_action":
        from .interpolated_initialization import interpolate_backbone

        result["mot"]["action"], audit = interpolate_backbone(result["mot"]["action"], tensors)
        import json

        print(
            json.dumps({"event": "action_initialization_verified", "mode": mode, **audit}), flush=True
        )
    if config["training"].get("scan_layers", False):
        import jax

        for name in ("video", "action"):
            blocks = result["mot"][name]["blocks"]
            result["mot"][name]["blocks"] = jax.tree.map(
                lambda *xs: np.stack(xs), *[blocks[i] for i in sorted(blocks)]
            )
    return result


def canonical_video_key(key):
    """Accept native Wan and Diffusers names, with no shape interpolation."""
    from .weight_mapping import _LINEAR_RENAMES

    key = key.removeprefix("model.diffusion_model.").removeprefix("model.")
    for old, new in _LINEAR_RENAMES.items():
        key = key.replace(old, new)
    if key.startswith("blocks."):
        for old, new in [
            (".norm2.", ".norm3."),
            (".attn1.", ".self_attn."),
            (".attn2.", ".cross_attn."),
            (".to_q.", ".q."),
            (".to_k.", ".k."),
            (".to_v.", ".v."),
            (".to_out.0.", ".o."),
            (".ffn.net.0.proj.", ".ffn.0."),
            (".ffn.net.2.", ".ffn.2."),
            (".scale_shift_table", ".modulation"),
        ]:
            key = key.replace(old, new)
    elif key == "scale_shift_table":
        key = "head.modulation"
    elif key.startswith("proj_out."):
        key = "head.head." + key.split(".", 1)[1]
    return key
