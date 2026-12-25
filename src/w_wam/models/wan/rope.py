import jax
import jax.numpy as jnp
import numpy as np

ROPE_THETA = 10000.0


class RopeShapeError(ValueError):
    pass


def rope_axis_dims(attn_head_dim: int) -> tuple[int, int, int]:
    if attn_head_dim % 2 != 0:
        raise RopeShapeError(f"attn_head_dim must be even, got {attn_head_dim}")
    hw_dim = 2 * (attn_head_dim // 6)
    frame_dim = attn_head_dim - 2 * hw_dim
    if frame_dim <= 0 or frame_dim % 2 != 0:
        raise RopeShapeError(f"attn_head_dim={attn_head_dim} does not split into three even RoPE axes")
    return (frame_dim, hw_dim, hw_dim)


def _cos_sin_table(dim: int, end: int, theta: float, freqs_dtype) -> tuple[np.ndarray, np.ndarray]:
    if dim % 2 != 0:
        raise RopeShapeError(f"RoPE axis width must be even, got {dim}")
    if end <= 0:
        raise RopeShapeError(f"RoPE table length must be positive, got {end}")
    fd = np.dtype(freqs_dtype)
    exponent = np.arange(0, dim, 2, dtype=fd) / np.array(dim, dtype=fd)
    inv_freqs = np.ones((), dtype=fd) / np.array(theta, dtype=fd) ** exponent
    angles = np.outer(np.arange(end, dtype=fd), inv_freqs)
    return (np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32))


def precompute_freqs_1d(
    attn_head_dim: int, end: int = 1024, *, theta: float = ROPE_THETA, freqs_dtype=np.float64
) -> tuple[jax.Array, jax.Array]:
    cos, sin = _cos_sin_table(attn_head_dim, end, theta, freqs_dtype)
    return (jnp.asarray(cos), jnp.asarray(sin))


def precompute_freqs_3d(
    attn_head_dim: int,
    latent_frames: int,
    latent_height_tokens: int,
    latent_width_tokens: int,
    *,
    theta: float = ROPE_THETA,
    freqs_dtype=np.float64,
) -> tuple[jax.Array, jax.Array]:
    grid = (latent_frames, latent_height_tokens, latent_width_tokens)
    if any(n <= 0 for n in grid):
        raise RopeShapeError(f"token grid must be positive, got {grid}")
    parts_cos, parts_sin = ([], [])
    for dim, size in zip(rope_axis_dims(attn_head_dim), grid):
        cos, sin = _cos_sin_table(dim, size, theta, freqs_dtype)
        parts_cos.append(cos)
        parts_sin.append(sin)

    def _grid_broadcast(parts: list[np.ndarray]) -> np.ndarray:
        f, h, w = grid
        blocks = [
            np.broadcast_to(parts[0][:, None, None, :], (f, h, w, parts[0].shape[-1])),
            np.broadcast_to(parts[1][None, :, None, :], (f, h, w, parts[1].shape[-1])),
            np.broadcast_to(parts[2][None, None, :, :], (f, h, w, parts[2].shape[-1])),
        ]
        return np.concatenate(blocks, axis=-1).reshape(f * h * w, -1)

    cos = _grid_broadcast(parts_cos)
    sin = _grid_broadcast(parts_sin)
    if cos.shape[-1] != attn_head_dim // 2:
        raise RopeShapeError(f"3D RoPE produced {cos.shape[-1]} pairs, expected {attn_head_dim // 2}")
    return (jnp.asarray(cos), jnp.asarray(sin))


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    if x.ndim != 4:
        raise RopeShapeError(f"apply_rope expects [B, S, heads, head_dim], got {x.shape}")
    seq_len, head_dim = (x.shape[1], x.shape[3])
    if cos.shape != sin.shape:
        raise RopeShapeError(f"cos {cos.shape} and sin {sin.shape} must have the same shape")
    if cos.shape != (seq_len, head_dim // 2):
        raise RopeShapeError(
            f"RoPE table {cos.shape} does not match tokens/head_dim {(seq_len, head_dim // 2)}"
        )
    out_dtype = x.dtype
    x_pairs = x.astype(jnp.float32).reshape(*x.shape[:-1], head_dim // 2, 2)
    even, odd = (x_pairs[..., 0], x_pairs[..., 1])
    cos_b = cos.astype(jnp.float32)[None, :, None, :]
    sin_b = sin.astype(jnp.float32)[None, :, None, :]
    rotated = jnp.stack([even * cos_b - odd * sin_b, even * sin_b + odd * cos_b], axis=-1)
    return rotated.reshape(x.shape).astype(out_dtype)
