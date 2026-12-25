import jax
import jax.numpy as jnp
import numpy as np

SINUSOID_THETA = 10000.0


def modulation(table, t):
    if t.ndim == 4:
        return tuple(x.squeeze(2) for x in jnp.split(table[None] + t.astype(jnp.float32), 6, axis=2))
    if t.ndim == 3:
        return tuple(jnp.split(table + t.astype(jnp.float32), 6, axis=1))
    raise ValueError("Expected timestep modulation [B,6,D] or [B,S,6,D]")


def modulate(normalized, shift, scale, dtype):
    return (normalized * (1 + scale) + shift).astype(dtype)


def residual(x, update, gate):
    return (x.astype(jnp.float32) + update.astype(jnp.float32) * gate).astype(x.dtype)


class EmbeddingShapeError(ValueError):
    pass


def _two_product(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    splitter = jnp.asarray(4097.0, jnp.float32)
    ta = a * splitter
    a_hi = ta - (ta - a)
    a_lo = a - a_hi
    tb = b * splitter
    b_hi = tb - (tb - b)
    b_lo = b - b_hi
    hi = a * b
    lo = a_hi * b_hi - hi + a_hi * b_lo + a_lo * b_hi + a_lo * b_lo
    return (hi, lo)


def sinusoidal_embedding_1d(dim: int, position: jax.Array, *, freqs_dtype=np.float64) -> jax.Array:
    if dim % 2 != 0:
        raise EmbeddingShapeError(f"sinusoidal dim must be even, got {dim}")
    half = dim // 2
    fd = np.dtype(freqs_dtype)
    exponent = -(np.arange(half, dtype=fd) / np.array(half, dtype=fd))
    inv_freqs = (np.array(SINUSOID_THETA, dtype=fd) ** exponent).astype(np.float64)
    inv_hi = inv_freqs.astype(np.float32)
    inv_lo = (inv_freqs - inv_hi.astype(np.float64)).astype(np.float32)
    pos = position[..., None].astype(jnp.float32)
    angle, residual = _two_product(pos, jnp.asarray(inv_hi))
    residual = residual + pos * jnp.asarray(inv_lo)
    cos_hi, sin_hi = (jnp.cos(angle), jnp.sin(angle))
    return jnp.concatenate([cos_hi - sin_hi * residual, sin_hi + cos_hi * residual], axis=-1)


class AttentionShapeError(ValueError):
    pass


def _expand_mask(mask: jax.Array, q_len: int, kv_len: int) -> jax.Array:
    """[S_q,S_kv] | [B,S_q,S_kv] | [B,1|H,S_q,S_kv] -> broadcastable [*,*,S_q,S_kv]."""
    if mask.shape[-2:] != (q_len, kv_len):
        raise AttentionShapeError(f"mask {mask.shape} must end in (q_len, kv_len) = {(q_len, kv_len)}")
    if mask.ndim == 2:
        return mask[None, None, :, :]
    if mask.ndim == 3:
        return mask[:, None, :, :]
    if mask.ndim == 4:
        return mask
    raise AttentionShapeError(f"mask must be 2D, 3D or 4D, got {mask.shape}")


def dot_product_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    mask: jax.Array | None = None,
    *,
    scale: float | None = None,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
    for name, arr in (("query", query), ("key", key), ("value", value)):
        if arr.ndim != 4:
            raise AttentionShapeError(f"{name} must be [B, S, heads, head_dim], got {arr.shape}")
    if key.shape[1] != value.shape[1]:
        raise AttentionShapeError(f"key/value length mismatch: {key.shape[1]} vs {value.shape[1]}")
    if query.shape[2] != key.shape[2] or query.shape[2] != value.shape[2]:
        raise AttentionShapeError("query/key/value must share the head count")
    if query.shape[3] != key.shape[3]:
        raise AttentionShapeError("query/key must share head_dim")
    head_dim = query.shape[3]
    scale = head_dim ** (-0.5) if scale is None else scale
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key, precision=precision) * scale
    if mask is not None:
        expanded = _expand_mask(mask, query.shape[1], key.shape[1])
        if expanded.dtype == jnp.bool_:
            logits = jnp.where(expanded, logits, jnp.finfo(logits.dtype).min)
        else:
            logits = logits + expanded.astype(logits.dtype)
    probs = jax.nn.softmax(logits, axis=-1).astype(value.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", probs, value, precision=precision)
