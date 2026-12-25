import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from comparison.action import embed_time
from comparison.expert import EmbeddingShapeError


class TimestepEmbedding(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        in_features: int,
        hidden_dim: int,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
    ):
        self.linear_1 = nnx.Linear(
            rngs=rngs,
            in_features=in_features,
            out_features=hidden_dim,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )
        self.linear_2 = nnx.Linear(
            rngs=rngs,
            in_features=hidden_dim,
            out_features=hidden_dim,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )

    def __call__(self, t_sin: jax.Array) -> jax.Array:
        return self.linear_2(jax.nn.silu(self.linear_1(t_sin)))


class TextEmbedding(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        in_features: int,
        hidden_dim: int,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
    ):
        self.linear_1 = nnx.Linear(
            rngs=rngs,
            in_features=in_features,
            out_features=hidden_dim,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )
        self.linear_2 = nnx.Linear(
            rngs=rngs,
            in_features=hidden_dim,
            out_features=hidden_dim,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )

    def __call__(self, context: jax.Array) -> jax.Array:
        return self.linear_2(jax.nn.gelu(self.linear_1(context)))


class ConditionEmbedder(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        hidden_dim: int,
        freq_dim: int,
        text_dim: int,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
        freqs_dtype=np.float64,
        cross_attention: bool = True,
    ):
        self.hidden_dim = hidden_dim
        self.freq_dim = freq_dim
        self.freqs_dtype = freqs_dtype
        self.time_embedder = TimestepEmbedding(
            rngs=rngs,
            in_features=freq_dim,
            hidden_dim=hidden_dim,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.time_proj = nnx.Linear(
            rngs=rngs,
            in_features=hidden_dim,
            out_features=6 * hidden_dim,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )
        self.text_embedder = (
            TextEmbedding(
                rngs=rngs,
                in_features=text_dim,
                hidden_dim=hidden_dim,
                param_dtype=param_dtype,
                precision=precision,
            )
            if cross_attention
            else None
        )

    def embed_time(self, timestep: jax.Array) -> tuple[jax.Array, jax.Array]:
        if timestep.ndim not in (1, 2):
            raise EmbeddingShapeError(
                f"timestep must be [B] (global) or [B, seq] (per-token), got {timestep.shape}"
            )
        return embed_time(
            timestep,
            self.freq_dim,
            self.time_embedder.linear_1,
            self.time_embedder.linear_2,
            self.time_proj,
            freqs_dtype=self.freqs_dtype,
        )

    def embed_text(self, context: jax.Array) -> jax.Array:
        return self.text_embedder(context)


class PatchEmbedding(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        in_channels: int,
        out_features: int,
        patch_size: tuple[int, int, int],
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
    ):
        self.in_channels = in_channels
        self.out_features = out_features
        self.patch_size = tuple(patch_size)
        self.dtype = dtype
        self.precision = precision
        kernel_shape = (*self.patch_size, in_channels, out_features)
        self.kernel = nnx.Param(
            nnx.initializers.xavier_uniform()(rngs.params(), kernel_shape, param_dtype)
        )
        self.bias = nnx.Param(jnp.zeros((out_features,), param_dtype))

    def __call__(self, latents: jax.Array) -> jax.Array:
        if latents.ndim != 5:
            raise EmbeddingShapeError(f"latents must be [B, C, T, H, W], got {latents.shape}")
        batch, channels, frames, height, width = latents.shape
        if channels != self.in_channels:
            raise EmbeddingShapeError(f"expected {self.in_channels} latent channels, got {channels}")
        p_t, p_h, p_w = self.patch_size
        for name, size, patch in (("T", frames, p_t), ("H", height, p_h), ("W", width, p_w)):
            if size % patch != 0:
                raise EmbeddingShapeError(f"latent {name}={size} is not divisible by patch {patch}")
        grid = (frames // p_t, height // p_h, width // p_w)
        x = jnp.transpose(latents, (0, 2, 3, 4, 1))
        x = x.reshape(batch, grid[0], p_t, grid[1], p_h, grid[2], p_w, channels)
        x = jnp.transpose(x, (0, 1, 3, 5, 2, 4, 6, 7))
        x = x.reshape(batch, grid[0] * grid[1] * grid[2], p_t * p_h * p_w * channels)
        kernel = self.kernel[...].reshape(-1, self.out_features)
        x, kernel, bias = (v.astype(self.dtype) for v in (x, kernel, self.bias[...]))
        return jnp.einsum("bsi,io->bso", x, kernel, precision=self.precision) + bias

    def grid_size(self, latents_shape: tuple[int, ...]) -> tuple[int, int, int]:
        """(f, h, w) token grid for a latent shape, without running the layer."""
        _, _, frames, height, width = latents_shape
        p_t, p_h, p_w = self.patch_size
        return (frames // p_t, height // p_h, width // p_w)
