import numpy as np


class FieldNormalizer:
    def __init__(self, stats, mode, dim):

        def vector(key):
            x = np.asarray(stats["global_" + key], np.float32)
            if x.shape != (dim,) or not np.isfinite(x).all():
                raise ValueError(f"invalid global_{key}: expected finite [{dim}]")
            return x

        self.dim = dim
        if mode == "z-score":
            mean, std = (vector("mean"), vector("std"))
            if np.any(std < 0):
                raise ValueError("negative standard deviation")
            self.scale = np.float32(1) / (std + np.float32(1e-08))
            self.offset = -mean / (std + np.float32(1e-08))
        else:
            if mode not in ("min/max", "q01/q99"):
                raise ValueError("unsupported normalization mode")
            low, high = (vector(k) for k in mode.split("/"))
            if np.any(high < low):
                raise ValueError("normalization maximum below minimum")
            span = high - low
            ignore = span < np.float32(0.0001)
            span[ignore] = 2.0
            self.scale = np.float32(2) / span
            self.offset = np.float32(-1) - self.scale * low
            self.offset[ignore] = -low[ignore]

    def forward(self, x):
        x = self._array(x)
        return np.clip(x * self.scale + self.offset, -5.0, 5.0)

    def backward(self, x):
        return (self._array(x) - self.offset) / self.scale

    def _array(self, x):
        x = np.asarray(x, np.float32)
        if x.ndim == 0 or x.shape[-1] != self.dim or (not np.isfinite(x).all()):
            raise ValueError(f"expected finite [...,{self.dim}] values")
        return x
