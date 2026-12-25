import numpy as np


def vision_metadata(grid_thw, config):
    """Coordinates in Qwen's spatial-merge order; groups isolate images/frames."""
    side = int(config.num_position_embeddings**0.5)
    if side * side != config.num_position_embeddings:
        raise ValueError("Vision position table must be square")
    m = config.spatial_merge_size
    coords, indices, weights, groups = ([], [], [], [])
    group_id = 0
    for t, h, w in np.asarray(grid_thw, dtype=int):
        if min(t, h, w) <= 0 or h % m or w % m:
            raise ValueError("Image grid must be positive and divisible by spatial_merge_size")
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        order = np.arange(h * w).reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
        co = np.stack((yy.ravel()[order], xx.ravel()[order]), -1)
        fy, fx = np.meshgrid(np.linspace(0, side - 1, h), np.linspace(0, side - 1, w), indexing="ij")
        y, x = (fy.ravel()[order], fx.ravel()[order])
        y0, x0 = (np.floor(y).astype(int), np.floor(x).astype(int))
        y1, x1 = (np.minimum(y0 + 1, side - 1), np.minimum(x0 + 1, side - 1))
        dy, dx = (y - y0, x - x0)
        idx = np.stack((y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1), -1)
        wt = np.stack(((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx), -1)
        for _ in range(t):
            coords.append(co)
            indices.append(idx)
            weights.append(wt)
            groups.append(np.full(h * w, group_id))
            group_id += 1
    return dict(
        vision_coords=np.concatenate(coords).astype(np.int32),
        vision_pos_indices=np.concatenate(indices).astype(np.int32),
        vision_pos_weights=np.concatenate(weights).astype(np.float32),
        vision_groups=np.concatenate(groups).astype(np.int32),
    )


def image_positions(ids, valid, grids, image_token_id, merge):
    """Qwen3-VL image MRoPE; raw video tokens are intentionally not accepted here."""
    result = np.ones((len(ids), 3), np.int32)
    image_indices = np.full(len(ids), -1, np.int32)
    locations = np.flatnonzero(valid)
    tokens = ids[locations]
    cursor = 0
    next_pos = 0
    image_offset = 0
    for t, h, w in np.asarray(grids, dtype=int).reshape(-1, 3):
        if t != 1:
            raise ValueError(
                "This observation adapter accepts still images; timestamped videos need a separate adapter"
            )
        hits = np.flatnonzero(tokens[cursor:] == image_token_id)
        if not len(hits):
            raise ValueError("Image grid has no matching image tokens")
        start = cursor + hits[0]
        ntext = start - cursor
        result[locations[cursor:start]] = (next_pos + np.arange(ntext))[:, None]
        next_pos += ntext
        hh, ww = (h // merge, w // merge)
        n = hh * ww
        if start + n > len(tokens) or not np.all(tokens[start : start + n] == image_token_id):
            raise ValueError("Image placeholder count differs from image grid")
        pos = np.stack((np.zeros(n, int), np.repeat(np.arange(hh), ww), np.tile(np.arange(ww), hh)), -1)
        result[locations[start : start + n]] = pos + next_pos
        image_indices[locations[start : start + n]] = image_offset + np.arange(n)
        image_offset += n
        next_pos += max(hh, ww)
        cursor = start + n
    if np.any(tokens[cursor:] == image_token_id):
        raise ValueError("Image tokens without matching grids")
    result[locations[cursor:]] = (next_pos + np.arange(len(tokens) - cursor))[:, None]
    return (result, image_indices)


def from_processor(processed, state, config, max_tokens, max_patches):
    ids = np.asarray(processed["input_ids"])[0]
    valid = np.asarray(processed.get("attention_mask", np.ones((1, len(ids)))))[0].astype(bool)
    if len(ids) > max_tokens:
        raise ValueError("Prompt exceeds max_tokens")
    grids = np.asarray(processed.get("image_grid_thw", []), dtype=int).reshape(-1, 3)
    pos, image_idx = image_positions(
        ids, valid, grids, config.image_token_id, config.vision.spatial_merge_size
    )
    out = dict(
        input_ids=np.pad(ids, (0, max_tokens - len(ids))).astype(np.int32),
        prefix_mask=np.pad(valid, (0, max_tokens - len(ids))),
        position_ids=np.pad(pos, ((0, max_tokens - len(ids)), (0, 0))),
        image_indices=np.pad(image_idx, (0, max_tokens - len(ids)), constant_values=-1),
        state=np.asarray(state, dtype=np.float32),
    )
    text_mask = np.asarray(processed.get("text_mask", valid & (image_idx < 0))).reshape(-1)
    if text_mask.shape != valid.shape:
        raise ValueError("text_mask must align with input_ids")
    out["text_mask"] = np.pad(
        text_mask.astype(bool) & valid & (image_idx < 0), (0, max_tokens - len(ids))
    )
    grid_capacity = max_patches // config.vision.spatial_merge_size**2
    if len(grids) > grid_capacity:
        raise ValueError("Image count exceeds patch capacity")
    out["image_grid_thw"] = np.pad(grids, ((0, grid_capacity - len(grids)), (0, 0))).astype(np.int32)
    if out["state"].shape != (config.state_dim,):
        raise ValueError("state shape does not match state_dim")
    if max_patches:
        v = config.vision
        if max_patches % v.spatial_merge_size**2:
            raise ValueError("max_patches must be divisible by spatial_merge_size squared")
        width = v.in_channels * v.temporal_patch_size * v.patch_size**2
        patches = np.asarray(processed.get("pixel_values", np.empty((0, width))), dtype=np.float32)
        if patches.shape != (sum(np.prod(g) for g in grids), width) or len(patches) > max_patches:
            raise ValueError("Patch count/shape mismatch or max_patches exceeded")
        out["patches"] = np.pad(patches, ((0, max_patches - len(patches)), (0, 0)))
        if len(grids):
            meta = vision_metadata(grids, v)
        else:
            meta = dict(
                vision_coords=np.empty((0, 2), np.int32),
                vision_pos_indices=np.empty((0, 4), np.int32),
                vision_pos_weights=np.empty((0, 4), np.float32),
                vision_groups=np.empty(0, np.int32),
            )
        for key, value in meta.items():
            padding = [(0, max_patches - len(value))] + [(0, 0)] * (value.ndim - 1)
            out[key] = np.pad(value, padding, constant_values=-1 if key == "vision_groups" else 0)
    elif len(grids):
        raise ValueError("Images supplied but max_patches is zero")
    return out


def stack_batch(examples):
    keys = set(examples[0])
    if any(set(e) != keys for e in examples):
        raise ValueError("Examples must have the same fields and padded shapes")
    return {key: np.stack([e[key] for e in examples]) for key in keys}


def normalize(x, mean, std):
    return (np.asarray(x) - np.asarray(mean)) / np.maximum(np.asarray(std), 1e-06)


def denormalize(x, mean, std):
    return np.asarray(x) * np.maximum(np.asarray(std), 1e-06) + np.asarray(mean)
