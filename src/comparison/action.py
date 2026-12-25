"""One action-block forward pass, with projections bound to each policy's parameter tree."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .expert import dot_product_attention, modulate, modulation, residual, sinusoidal_embedding_1d

Projection = Callable[[jax.Array], jax.Array]
QKV = tuple[jax.Array, jax.Array, jax.Array]


def embed_time(timestep, width, linear_in, linear_out, projection, *, freqs_dtype=np.float64):
    features = sinusoidal_embedding_1d(width, timestep, freqs_dtype=freqs_dtype)
    t = linear_out(jax.nn.silu(linear_in(features)))
    gates = projection(jax.nn.silu(t))
    return t, gates.reshape(*t.shape[:-1], 6, t.shape[-1])


@dataclass(frozen=True)
class ActionBlock:
    """Each policy binds its own Q/K rotation and projections, without copying weights."""

    table: jax.Array
    norm_attention: Projection
    project_qkv: Callable[[jax.Array], QKV]
    project_out: Projection
    norm_ffn: Projection
    ffn_in: Projection
    ffn_out: Projection
    cross_attention: Projection | None = None
    precision: jax.lax.Precision | None = None

    def __call__(self, x, time, prefix_k, prefix_v, mask, *, prefix_q=None, shard=None):
        """Return updated actions and, for a joint attention call, the backbone's attention rows."""
        shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = modulation(self.table, time)
        normalized = self.norm_attention(x.astype(jnp.float32))
        q, k, v = self.project_qkv(modulate(normalized, shift, scale, x.dtype))

        # Wan computes video and action rows together. With a cached prefix only action queries run.
        if prefix_q is not None:
            q = jnp.concatenate((prefix_q, q), axis=1)
        k = jnp.concatenate((prefix_k, k), axis=1)
        v = jnp.concatenate((prefix_v, v), axis=1)
        if shard is not None:
            q, k, v = shard(q), shard(k), shard(v)
        out = dot_product_attention(q, k, v, mask, precision=self.precision)
        if shard is not None:
            out = shard(out)
        prefix_out = None
        if prefix_q is not None:
            length = prefix_q.shape[1]
            prefix_out, out = out[:, :length], out[:, length:]

        x = residual(x, self.project_out(out), gate)
        if self.cross_attention is not None:
            x = x + self.cross_attention(x)
        normalized = self.norm_ffn(x.astype(jnp.float32))
        hidden = modulate(normalized, shift_ffn, scale_ffn, x.dtype)
        update = self.ffn_out(jax.nn.gelu(self.ffn_in(hidden), approximate=True))
        return residual(x, update, gate_ffn), prefix_out
