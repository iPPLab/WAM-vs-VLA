import numpy as np


def _aa_bilinear_taps(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    scale = in_size / out_size
    support = max(scale, 1.0)
    invscale = 1.0 / scale if scale > 1.0 else 1.0
    rows = []
    for i in range(out_size):
        centre = scale * (i + 0.5)
        first = max(int(centre - support + 0.5), 0)
        last = min(int(centre + support + 0.5), in_size)
        offsets = np.arange(first, last, dtype=np.int64)
        w = 1.0 - np.abs((offsets - centre + 0.5) * invscale)
        w = np.where(w > 0.0, w, 0.0)
        total = w.sum()
        if total <= 0.0:
            raise AssertionError(f"degenerate resize weights at output row {i} ({in_size}->{out_size})")
        rows.append((offsets, w / total))
    k = max((len(o) for o, _ in rows))
    idx = np.zeros((out_size, k), np.int64)
    weight = np.zeros((out_size, k), np.float64)
    for i, (offsets, w) in enumerate(rows):
        idx[i, : len(offsets)] = offsets
        idx[i, len(offsets) :] = offsets[-1]
        weight[i, : len(w)] = w
    return (idx, weight.astype(np.float32))


_TAP_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _taps(in_size: int, out_size: int):
    key = (in_size, out_size)
    if key not in _TAP_CACHE:
        _TAP_CACHE[key] = _aa_bilinear_taps(in_size, out_size)
    return _TAP_CACHE[key]


def _resize_axis(x: np.ndarray, axis: int, out_size: int) -> np.ndarray:
    if x.shape[axis] == out_size:
        return x
    idx, weight = _taps(x.shape[axis], out_size)
    shape = list(x.shape)
    shape[axis] = out_size
    out = np.zeros(shape, np.float32)
    wshape = [1] * x.ndim
    wshape[axis] = out_size
    for j in range(idx.shape[1]):
        out += np.take(x, idx[:, j], axis=axis) * weight[:, j].reshape(wshape)
    return out


def resize_bilinear_aa(frames: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    if frames.dtype != np.float32:
        raise ValueError(f"resize expects float32 pixels, got {frames.dtype}")
    if frames.ndim < 3:
        raise ValueError(f"resize expects [..., h, w, c], got shape {frames.shape}")
    x = _resize_axis(frames, frames.ndim - 3, out_h)
    return _resize_axis(x, x.ndim - 2, out_w)
