class ConversionError(ValueError):
    pass


_LINEAR_RENAMES = {
    "condition_embedder.time_embedder.linear_1": "time_embedding.0",
    "condition_embedder.time_embedder.linear_2": "time_embedding.2",
    "condition_embedder.time_proj": "time_projection.1",
    "condition_embedder.text_embedder.linear_1": "text_embedding.0",
    "condition_embedder.text_embedder.linear_2": "text_embedding.2",
}
_ATTENTION_RENAMES = {"attn1": "self_attn", "attn2": "cross_attn"}
_PROJECTION_RENAMES = {"query": "q", "key": "k", "value": "v", "proj_attn": "o"}
_LEAF_RENAMES = {"kernel": "weight", "scale": "weight", "bias": "bias"}
_VIDEO_ONLY_TOP_LEVEL = ("patch_embedding.", "scale_shift_table")


def to_torch_layout(key: str, array):
    """flax parameter -> the torch tensor it came from (transpose / permute / as-is)."""
    import numpy as np

    array = np.asarray(array)
    if not key.endswith(".kernel"):
        return array
    if array.ndim == 5:
        return np.transpose(array, (4, 3, 0, 1, 2))
    if array.ndim == 2:
        return array.T
    raise ConversionError(f"{key}: a .kernel must be 2-D (Linear) or 5-D (Conv3d), got {array.shape}")


def from_torch_layout(key: str, array):
    """Inverse of :func:`to_torch_layout`."""
    import numpy as np

    array = np.asarray(array)
    if not key.endswith(".kernel"):
        return array
    if array.ndim == 5:
        return np.transpose(array, (2, 3, 4, 1, 0))
    if array.ndim == 2:
        return array.T
    raise ConversionError(f"{key}: a .kernel must be 2-D (Linear) or 5-D (Conv3d), got {array.shape}")


def jax_to_torch_key(key: str, tower: str) -> str:
    if tower not in ("video", "action"):
        raise ConversionError(f"tower must be 'video' or 'action', got {tower!r}")
    head, _, leaf = key.rpartition(".")
    if leaf not in _LEAF_RENAMES and (not key.endswith("_table")):
        raise ConversionError(f"unrecognised parameter leaf in {key!r}")
    torch_leaf = _LEAF_RENAMES.get(leaf)
    if key in ("scale_shift_table", "blocks.adaln_scale_shift_table"):
        return "head.modulation"
    if head in _LINEAR_RENAMES:
        return f"{_LINEAR_RENAMES[head]}.{torch_leaf}"
    if head == "patch_embedding":
        if tower == "action":
            raise ConversionError("the action expert has no patch_embedding")
        return f"patch_embedding.{torch_leaf}"
    if head == "action_encoder":
        if tower == "video":
            raise ConversionError("the video expert has no action_encoder")
        return f"action_encoder.{torch_leaf}"
    if head == "proj_out":
        return f"head.head.{torch_leaf}" if tower == "video" else f"head.{torch_leaf}"
    if key.startswith("blocks."):
        _, index, rest = key.split(".", 2)
        if rest == "adaln_scale_shift_table":
            return f"blocks.{index}.modulation"
        parts = rest.split(".")
        if parts[0] in _ATTENTION_RENAMES:
            attn = _ATTENTION_RENAMES[parts[0]]
            if parts[1] in _PROJECTION_RENAMES:
                return f"blocks.{index}.{attn}.{_PROJECTION_RENAMES[parts[1]]}.{torch_leaf}"
            if parts[1] in ("norm_q", "norm_k"):
                return f"blocks.{index}.{attn}.{parts[1]}.weight"
        if parts[0] == "norm2":
            return f"blocks.{index}.norm3.{torch_leaf}"
        if parts[:3] == ["ffn", "act_fn", "proj"]:
            return f"blocks.{index}.ffn.0.{torch_leaf}"
        if parts[:2] == ["ffn", "proj_out"]:
            return f"blocks.{index}.ffn.2.{torch_leaf}"
    raise ConversionError(f"no torch name known for {key!r} (tower {tower})")
