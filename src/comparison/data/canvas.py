from functools import lru_cache

import numpy as np


@lru_cache(maxsize=32)
def _taps(in_size, out_size):
    scale = np.float32(in_size / out_size)
    support = max(scale, np.float32(1))
    invscale = np.float32(1) / support
    rows = []
    for i in range(out_size):
        centre = scale * np.float32(i + 0.5)
        first = max(int(centre - support + 0.5), 0)
        last = min(int(centre + support + 0.5), in_size)
        indices = np.arange(first, last, dtype=np.int64)
        distance = (indices.astype(np.float32) - centre + np.float32(0.5)) * invscale
        weights = np.maximum(np.float32(1) - np.abs(distance), np.float32(0))
        rows.append((indices, weights / weights.sum()))
    size = max((len(indices) for indices, _ in rows))
    indices = np.empty((out_size, size), np.int64)
    weights = np.zeros((out_size, size), np.float32)
    for i, (idx, w) in enumerate(rows):
        indices[i, : len(idx)] = idx
        indices[i, len(idx) :] = idx[-1]
        weights[i, : len(w)] = w
    return (indices, weights)


def _resize_axis(image, axis, size):
    if image.shape[axis] == size:
        return image
    indices, weights = _taps(image.shape[axis], size)
    shape = list(image.shape)
    shape[axis] = size
    output = np.zeros(shape, np.float32)
    broadcast = [1] * image.ndim
    broadcast[axis] = size
    for j in range(indices.shape[1]):
        output += np.take(image, indices[:, j], axis=axis) * weights[:, j].reshape(broadcast)
    return output


def _resize(image, height, width):
    return _resize_axis(_resize_axis(image, 0, height), 1, width)


def compose_multicamera_canvas(images, *, height, width, layout):
    """Resize RGB cameras in float32, then concatenate in the configured order."""
    if layout not in ("horizontal", "vertical") or not images:
        raise ValueError("requires images and a horizontal/vertical layout")
    tiles = [
        _resize(np.asarray(image, np.float32) / np.float32(255), height, width) for image in images
    ]
    return np.concatenate(tiles, axis=1 if layout == "horizontal" else 0)


def compose_robotwin_canvas(images):
    if len(images) != 3:
        raise ValueError("RoboTwin canvas requires head, left_wrist, right_wrist")
    sources = [
        _resize(np.asarray(image.convert("RGB"), np.float32) / np.float32(255), 240, 320)
        for image in images
    ]
    top = _resize(sources[0], 256, 320)
    bottom = np.concatenate([_resize(x, 128, 160) for x in sources[1:]], axis=1)
    return np.concatenate((top, bottom), axis=0)


def compose_robotwin_deployment_canvas(images):
    from PIL import Image

    if len(images) != 3:
        raise ValueError("RoboTwin canvas requires head, left_wrist, right_wrist")
    tiles = [
        np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
        for image, size in zip(images, ((320, 256), (160, 128), (160, 128)), strict=True)
    ]
    return np.concatenate((tiles[0], np.concatenate(tiles[1:], axis=1)), axis=0)


def compose_robocasa_canvas(images, *, tile_size=176):
    """Wrist above left/right: H352 W352, no rotation or channel flip."""
    if len(images) != 3 or tile_size <= 0:
        raise ValueError("RoboCasa requires wrist, left, right and a positive tile size")
    sources = [np.asarray(x, np.float32) / np.float32(255) for x in images]
    top = _resize(sources[0], tile_size, 2 * tile_size)
    bottom = np.concatenate([_resize(x, tile_size, tile_size) for x in sources[1:]], axis=1)
    return np.concatenate([top, bottom], axis=0)
