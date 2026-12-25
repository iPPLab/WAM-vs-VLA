import jax
import jax.numpy as jnp
from flax import nnx

from comparison.expert import AttentionShapeError, dot_product_attention

from .rope import apply_rope


class _AttentionBase(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        query_dim: int,
        num_heads: int,
        head_dim: int,
        inner_dim: int | None = None,
        eps: float = 1e-06,
        qk_norm: bool = True,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
    ):
        inner_dim = num_heads * head_dim if inner_dim is None else inner_dim
        if inner_dim != num_heads * head_dim:
            raise AttentionShapeError(
                f"inner_dim {inner_dim} must equal num_heads*head_dim = {num_heads * head_dim}"
            )
        self.query_dim = query_dim
        self.inner_dim = inner_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        self.dtype = dtype
        self.precision = precision

        def _linear(in_features: int, out_features: int) -> nnx.Linear:
            return nnx.Linear(
                rngs=rngs,
                in_features=in_features,
                out_features=out_features,
                use_bias=True,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=nnx.initializers.lecun_normal(),
            )

        self.query = _linear(query_dim, inner_dim)
        self.key = _linear(query_dim, inner_dim)
        self.value = _linear(query_dim, inner_dim)
        self.proj_attn = _linear(inner_dim, query_dim)
        self.norm_q = nnx.data(None)
        self.norm_k = nnx.data(None)
        if qk_norm:
            self.norm_q = nnx.RMSNorm(
                num_features=inner_dim, rngs=rngs, epsilon=eps, dtype=dtype, param_dtype=param_dtype
            )
            self.norm_k = nnx.RMSNorm(
                num_features=inner_dim, rngs=rngs, epsilon=eps, dtype=dtype, param_dtype=param_dtype
            )

    def _split_heads(self, x: jax.Array) -> jax.Array:
        return x.reshape(*x.shape[:-1], self.num_heads, self.head_dim)

    def _merge_heads(self, x: jax.Array) -> jax.Array:
        return x.reshape(*x.shape[:-2], self.inner_dim)

    def project_out(self, attn_out: jax.Array) -> jax.Array:
        """[B, S, num_heads, head_dim] -> [B, S, query_dim]."""
        if attn_out.ndim != 4:
            raise AttentionShapeError(f"attn_out must be [B, S, heads, head_dim], got {attn_out.shape}")
        return self.proj_attn(self._merge_heads(attn_out))


class SelfAttention(_AttentionBase):
    def project_qkv(
        self, x: jax.Array, cos: jax.Array | None = None, sin: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        if self.qk_norm:
            query = self.norm_q(query)
            key = self.norm_k(key)
        query, key, value = (self._split_heads(v) for v in (query, key, value))
        if (cos is None) != (sin is None):
            raise AttentionShapeError("cos and sin must be given together")
        if cos is not None:
            query = apply_rope(query, cos, sin)
            key = apply_rope(key, cos, sin)
        return (query, key, value)

    def __call__(
        self,
        x: jax.Array,
        cos: jax.Array | None = None,
        sin: jax.Array | None = None,
        mask: jax.Array | None = None,
    ) -> jax.Array:
        query, key, value = self.project_qkv(x, cos, sin)
        attn_out = dot_product_attention(query, key, value, mask, precision=self.precision)
        return self.project_out(attn_out)


class CrossAttention(_AttentionBase):
    def compute_kv(self, context: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Context K/V, post-RMSNorm, pre head-split: each [B, L, inner_dim]."""
        key = self.key(context)
        value = self.value(context)
        if self.qk_norm:
            key = self.norm_k(key)
        return (key, value)

    def __call__(
        self,
        x: jax.Array,
        context: jax.Array | None = None,
        mask: jax.Array | None = None,
        cached_kv: tuple[jax.Array, jax.Array] | None = None,
    ) -> jax.Array:
        if (context is None) == (cached_kv is None):
            raise AttentionShapeError("pass exactly one of context / cached_kv")
        query = self.query(x)
        if self.qk_norm:
            query = self.norm_q(query)
        key, value = cached_kv if cached_kv is not None else self.compute_kv(context)
        query, key, value = (self._split_heads(v) for v in (query, key, value))
        attn_out = dot_product_attention(query, key, value, mask, precision=self.precision)
        return self.project_out(attn_out)
