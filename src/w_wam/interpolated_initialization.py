import hashlib

import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict

from .models.action_dit import ACTION_ONLY_KEYS
from .weight_mapping import from_torch_layout, jax_to_torch_key, to_torch_layout


def resize_tensor(source, target_shape):
    import torch.nn.functional as functional

    source = source.detach().cpu().float()
    if source.ndim != len(target_shape):
        raise ValueError(f"interpolation rank mismatch: {source.shape} -> {target_shape}")
    out = source
    for axis, size in enumerate(target_shape):
        if out.shape[axis] == size:
            continue
        perm = [i for i in range(out.ndim) if i != axis] + [axis]
        inverse = [perm.index(i) for i in range(out.ndim)]
        moved = out.permute(*perm).contiguous()
        prefix = moved.shape[:-1]
        out = (
            functional.interpolate(
                moved.reshape(-1, 1, moved.shape[-1]), size=size, mode="linear", align_corners=True
            )
            .reshape(*prefix, size)
            .permute(*inverse)
            .contiguous()
        )
    if source.ndim >= 2 and source.shape[-1] != target_shape[-1]:
        out = out * (float(source.shape[-1]) / float(target_shape[-1])) ** 0.5
    return out


def interpolate_backbone(random_action, video_tensors):
    flat = flatten_dict(random_action)
    keys = {".".join(map(str, path)) for path in flat}
    if not ACTION_ONLY_KEYS <= keys:
        raise ValueError("action encoder/head skip keys are missing")
    if any("attn2" in key or "text_embedder" in key or ".norm2." in key for key in keys):
        raise ValueError("interpolation ablation requires a no-cross action expert")
    mapping = {key: jax_to_torch_key(key, "action") for key in keys - ACTION_ONLY_KEYS}
    result, copied, resized, changed = ({}, 0, 0, 0)
    digest = hashlib.sha256()
    for path, random_value in flat.items():
        key = ".".join(map(str, path))
        if key in ACTION_ONLY_KEYS:
            result[path] = random_value
            continue
        source_key = mapping[key]
        if source_key not in video_tensors:
            raise ValueError(f"missing Wan source for AE backbone: {source_key}")
        source = video_tensors[source_key]
        target_shape = to_torch_layout(key, random_value).shape
        value = from_torch_layout(key, resize_tensor(source, target_shape).numpy()).copy()
        if value.shape != random_value.shape or not np.isfinite(value).all():
            raise ValueError(f"invalid interpolated AE tensor: {key}")
        same_shape = tuple(source.shape) == target_shape
        copied += int(same_shape)
        resized += int(not same_shape)
        changed += int(not np.array_equal(value, random_value))
        digest.update(key.encode() + b"\x00")
        digest.update(value.tobytes())
        result[path] = value
    if copied + resized != len(flat) - len(ACTION_ONLY_KEYS) or resized == 0 or changed == 0:
        raise ValueError("AE interpolation did not replace the complete backbone")
    return (
        unflatten_dict(result),
        dict(
            algorithm="sequential_1d_linear_align_corners_true",
            alpha_scaling="sqrt_source_last_dim_over_target_last_dim",
            copied=copied,
            interpolated=resized,
            changed_from_random=changed,
            random_preserved=sorted(ACTION_ONLY_KEYS),
            backbone_sha256=digest.hexdigest(),
        ),
    )
