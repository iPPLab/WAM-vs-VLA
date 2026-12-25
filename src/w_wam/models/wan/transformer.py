from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from comparison.expert import modulate, modulation, residual

from ...config import VideoDiTConfig
from .attention import CrossAttention, SelfAttention, dot_product_attention
from .embeddings import ConditionEmbedder, PatchEmbedding
from .rope import precompute_freqs_3d

VIDEO_MASK_MODES = ("first_frame_causal", "bidirectional")
REMAT_POLICIES = ("none", "full")


class WanVideoDiTConfigError(ValueError):
    pass


class FP32LayerNorm(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs, dim: int, eps: float, elementwise_affine: bool):
        del rngs
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.scale = nnx.Param(jnp.ones((dim,), jnp.float32))
            self.bias = nnx.Param(jnp.zeros((dim,), jnp.float32))
        else:
            self.scale = None
            self.bias = None

    def __call__(self, inputs: jax.Array) -> jax.Array:
        orig_dtype = inputs.dtype
        x = inputs.astype(jnp.float32)
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
        x = (x - mean) * jax.lax.rsqrt(var + self.eps)
        if self.elementwise_affine:
            x = x * self.scale[...].astype(jnp.float32) + self.bias[...].astype(jnp.float32)
        return x.astype(orig_dtype)


class _ApproximateGELU(nnx.Module):
    """`ffn.act_fn` in the checkpoint: Linear(dim, ffn_dim) then GELU(tanh)."""

    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        dim_in: int,
        dim_out: int,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision | None,
    ):
        self.proj = nnx.Linear(
            rngs=rngs,
            in_features=dim_in,
            out_features=dim_out,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return jax.nn.gelu(self.proj(x))


class WanFeedForward(nnx.Module):
    """Linear(H, ffn) -> GELU(tanh) -> Linear(ffn, H), both biased."""

    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        dim: int,
        ffn_dim: int,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
    ):
        self.act_fn = _ApproximateGELU(
            rngs=rngs,
            dim_in=dim,
            dim_out=ffn_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.proj_out = nnx.Linear(
            rngs=rngs,
            in_features=ffn_dim,
            out_features=dim,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.proj_out(self.act_fn(x))


def video_self_attention_mask_numpy(tokens_per_frame: int, num_frames: int) -> np.ndarray:
    if tokens_per_frame <= 0 or num_frames <= 0:
        raise WanVideoDiTConfigError(
            f"tokens_per_frame and num_frames must be positive, got {tokens_per_frame}, {num_frames}"
        )
    seq_len = tokens_per_frame * num_frames
    mask = np.ones((seq_len, seq_len), dtype=bool)
    mask[:tokens_per_frame, tokens_per_frame:] = False
    return mask


def build_video_self_attention_mask(tokens_per_frame: int, num_frames: int) -> jax.Array:
    return jnp.asarray(video_self_attention_mask_numpy(tokens_per_frame, num_frames))


def unpatchify(x: jax.Array, grid: tuple[int, int, int], patch_size: tuple[int, int, int]) -> jax.Array:
    batch = x.shape[0]
    p_t, p_h, p_w = patch_size
    f, h, w = grid
    x = x.reshape(batch, f, h, w, p_t, p_h, p_w, -1)
    x = jnp.transpose(x, (0, 7, 1, 4, 2, 5, 3, 6))
    return x.reshape(batch, -1, f * p_t, h * p_h, w * p_w)


def build_token_timesteps(timestep: jax.Array, num_frames: int, tokens_per_frame: int) -> jax.Array:
    if timestep.ndim != 1:
        raise WanVideoDiTConfigError(f"timestep must be [B], got {timestep.shape}")
    per_frame = jnp.broadcast_to(
        timestep.astype(jnp.float32)[:, None, None], (timestep.shape[0], num_frames, tokens_per_frame)
    )
    return per_frame.at[:, 0, :].set(0.0).reshape(timestep.shape[0], -1)


class VideoPreState(NamedTuple):
    tokens: jax.Array
    t: jax.Array
    t_mod: jax.Array
    context: jax.Array
    context_mask: jax.Array | None
    cos: jax.Array
    sin: jax.Array
    grid: tuple[int, int, int]
    tokens_per_frame: int


class WanDiTBlock(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-06,
        cross_attention: bool = True,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
    ):
        self.dim = dim
        attn_kwargs = dict(
            rngs=rngs,
            query_dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.norm1 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False)
        self.attn1 = SelfAttention(**attn_kwargs)
        self.norm2 = (
            FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=True)
            if cross_attention
            else None
        )
        self.attn2 = CrossAttention(**attn_kwargs) if cross_attention else None
        self.norm3 = FP32LayerNorm(rngs=rngs, dim=dim, eps=eps, elementwise_affine=False)
        self.ffn = WanFeedForward(
            rngs=rngs,
            dim=dim,
            ffn_dim=ffn_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.adaln_scale_shift_table = nnx.Param(
            jax.random.normal(rngs.params(), (1, 6, dim), dtype=param_dtype) / dim**0.5
        )

    def modulation(self, t_mod: jax.Array) -> tuple[jax.Array, ...]:
        return modulation(self.adaln_scale_shift_table[...], t_mod)

    def pre_attention(
        self, x: jax.Array, t_mod: jax.Array, cos: jax.Array | None = None, sin: jax.Array | None = None
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, ...]]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.modulation(t_mod)
        normed = modulate(self.norm1(x.astype(jnp.float32)), shift_msa, scale_msa, x.dtype)
        qkv = self.attn1.project_qkv(normed, cos, sin)
        return (qkv, (gate_msa, shift_mlp, scale_mlp, gate_mlp))

    def post_attention(
        self,
        x: jax.Array,
        attn_out: jax.Array,
        gates: tuple[jax.Array, ...],
        context: jax.Array | None = None,
        context_mask: jax.Array | None = None,
        cached_kv: tuple[jax.Array, jax.Array] | None = None,
    ) -> jax.Array:
        gate_msa, shift_mlp, scale_mlp, gate_mlp = gates
        projected = self.attn1.project_out(attn_out)
        x = residual(x, projected, gate_msa)
        if self.attn2 is not None:
            cross_in = self.norm2(x.astype(jnp.float32)).astype(x.dtype)
            cross_context = None if cached_kv is not None else context
            x = x + self.attn2(cross_in, cross_context, context_mask, cached_kv=cached_kv)
        ffn_in = modulate(self.norm3(x.astype(jnp.float32)), shift_mlp, scale_mlp, x.dtype)
        return residual(x, self.ffn(ffn_in), gate_mlp)

    def __call__(
        self,
        x: jax.Array,
        context: jax.Array,
        t_mod: jax.Array,
        cos: jax.Array | None = None,
        sin: jax.Array | None = None,
        self_attn_mask: jax.Array | None = None,
        context_mask: jax.Array | None = None,
        cached_kv: tuple[jax.Array, jax.Array] | None = None,
    ) -> jax.Array:
        (query, key, value), gates = self.pre_attention(x, t_mod, cos, sin)
        attn_out = dot_product_attention(
            query, key, value, self_attn_mask, precision=self.attn1.precision
        )
        return self.post_attention(x, attn_out, gates, context, context_mask, cached_kv)

    def compute_context_kv(self, context: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Cross-attention K/V for a context that is constant across denoising steps."""
        return self.attn2.compute_kv(context)


class WanVideoDiT(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        in_channels: int,
        out_channels: int,
        hidden_dim: int,
        ffn_dim: int,
        num_heads: int,
        head_dim: int,
        num_layers: int,
        freq_dim: int,
        text_dim: int,
        patch_size: tuple[int, int, int],
        eps: float = 1e-06,
        per_token_timestep: bool = True,
        video_attention_mask_mode: str = "first_frame_causal",
        scan_layers: bool = False,
        remat_policy: str = "none",
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
        freqs_dtype=np.float64,
    ):
        if hidden_dim != num_heads * head_dim:
            raise WanVideoDiTConfigError(
                f"the video expert requires hidden_dim == num_heads*head_dim, got {hidden_dim} vs {num_heads * head_dim}"
            )
        if video_attention_mask_mode not in VIDEO_MASK_MODES:
            raise WanVideoDiTConfigError(
                f"video_attention_mask_mode must be one of {VIDEO_MASK_MODES}, got {video_attention_mask_mode!r}"
            )
        if remat_policy not in REMAT_POLICIES:
            raise WanVideoDiTConfigError(
                f"remat_policy must be one of {REMAT_POLICIES}, got {remat_policy!r}"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.patch_size = tuple(patch_size)
        self.eps = eps
        self.per_token_timestep = per_token_timestep
        self.video_attention_mask_mode = video_attention_mask_mode
        self.scan_layers = scan_layers
        self.remat_policy = remat_policy
        self.dtype = dtype
        self.precision = precision
        self.freqs_dtype = freqs_dtype
        self.patch_embedding = PatchEmbedding(
            rngs=rngs,
            in_channels=in_channels,
            out_features=hidden_dim,
            patch_size=self.patch_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.condition_embedder = ConditionEmbedder(
            rngs=rngs,
            hidden_dim=hidden_dim,
            freq_dim=freq_dim,
            text_dim=text_dim,
            param_dtype=param_dtype,
            precision=precision,
            freqs_dtype=freqs_dtype,
        )
        block_kwargs = dict(
            dim=hidden_dim,
            ffn_dim=ffn_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        if scan_layers:

            @nnx.split_rngs(splits=num_layers)
            @nnx.vmap(
                in_axes=0, out_axes=0, transform_metadata={nnx.PARTITION_NAME: "layers_per_stage"}
            )
            def init_block(block_rngs: nnx.Rngs) -> WanDiTBlock:
                return WanDiTBlock(rngs=block_rngs, **block_kwargs)

            self.blocks = init_block(rngs)
        else:
            self.blocks = nnx.data([WanDiTBlock(rngs=rngs, **block_kwargs) for _ in range(num_layers)])
        self.norm_out = FP32LayerNorm(rngs=rngs, dim=hidden_dim, eps=eps, elementwise_affine=False)
        self.proj_out = nnx.Linear(
            rngs=rngs,
            in_features=hidden_dim,
            out_features=out_channels * int(np.prod(self.patch_size)),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )
        self.scale_shift_table = nnx.Param(
            jax.random.normal(rngs.params(), (1, 2, hidden_dim), dtype=param_dtype) / hidden_dim**0.5
        )

    @classmethod
    def from_config(cls, config: VideoDiTConfig, *, rngs: nnx.Rngs, **overrides) -> "WanVideoDiT":
        if config.has_image_input or config.require_clip_embedding or config.require_vae_embedding:
            raise WanVideoDiTConfigError("Expected the Wan TI2V-5B input configuration")
        if config.action_conditioned:
            raise WanVideoDiTConfigError("Wan video blocks require action_conditioned=False")
        per_token = config.seperated_timestep and config.fuse_vae_embedding_in_latents
        if not per_token:
            raise WanVideoDiTConfigError(
                "W-WAM requires seperated_timestep and fuse_vae_embedding_in_latents"
            )
        kwargs = dict(
            in_channels=config.in_dim,
            out_channels=config.out_dim,
            hidden_dim=config.hidden_dim,
            ffn_dim=config.ffn_dim,
            num_heads=config.num_heads,
            head_dim=config.attn_head_dim,
            num_layers=config.num_layers,
            freq_dim=config.freq_dim,
            text_dim=config.text_dim,
            patch_size=config.patch_size,
            eps=config.eps,
            per_token_timestep=True,
            video_attention_mask_mode=config.video_attention_mask_mode,
        )
        kwargs.update(overrides)
        return cls(rngs=rngs, **kwargs)

    def rope_tables(self, grid: tuple[int, int, int]) -> tuple[jax.Array, jax.Array]:
        return precompute_freqs_3d(self.head_dim, *grid, freqs_dtype=self.freqs_dtype)

    def self_attention_mask(self, grid: tuple[int, int, int]) -> jax.Array | None:
        if self.video_attention_mask_mode == "bidirectional":
            return None
        return build_video_self_attention_mask(grid[1] * grid[2], grid[0])

    def pre_dit(
        self,
        latents: jax.Array,
        timestep: jax.Array,
        context: jax.Array,
        context_mask: jax.Array | None = None,
    ) -> VideoPreState:
        grid = self.patch_embedding.grid_size(latents.shape)
        tokens_per_frame = grid[1] * grid[2]
        tokens = self.patch_embedding(latents)
        if timestep.ndim == 2:
            token_timesteps = timestep.astype(jnp.float32)
        elif self.per_token_timestep:
            token_timesteps = build_token_timesteps(timestep, grid[0], tokens_per_frame)
        else:
            token_timesteps = timestep
        if token_timesteps.ndim == 2 and token_timesteps.shape[1] != tokens.shape[1]:
            raise WanVideoDiTConfigError(
                f"per-token timestep length {token_timesteps.shape[1]} != {tokens.shape[1]} tokens"
            )
        t, t_mod = self.condition_embedder.embed_time(token_timesteps)
        context_emb = self.condition_embedder.embed_text(context)
        expanded_mask = None
        if context_mask is not None:
            if context_mask.ndim != 2 or context_mask.shape != context.shape[:2]:
                raise WanVideoDiTConfigError(
                    f"context_mask must be [B, L] matching context {context.shape[:2]}, got {context_mask.shape}"
                )
            expanded_mask = jnp.broadcast_to(
                context_mask[:, None, :],
                (context_mask.shape[0], tokens.shape[1], context_mask.shape[1]),
            )
        cos, sin = self.rope_tables(grid)
        return VideoPreState(
            tokens=tokens,
            t=t,
            t_mod=t_mod,
            context=context_emb.astype(tokens.dtype),
            context_mask=expanded_mask,
            cos=cos,
            sin=sin,
            grid=grid,
            tokens_per_frame=tokens_per_frame,
        )

    def _block_body(self):

        def body(block: WanDiTBlock, x, context, t_mod, cos, sin, self_attn_mask, context_mask):
            return block(x, context, t_mod, cos, sin, self_attn_mask, context_mask)

        if self.remat_policy == "full":
            return nnx.remat(body, prevent_cse=not self.scan_layers, policy=None)
        return body

    def run_blocks(
        self,
        tokens: jax.Array,
        context: jax.Array,
        t_mod: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        self_attn_mask: jax.Array | None = None,
        context_mask: jax.Array | None = None,
    ) -> jax.Array:
        body = self._block_body()
        args = (context, t_mod, cos, sin, self_attn_mask, context_mask)
        if not self.scan_layers:
            for block in self.blocks:
                tokens = body(block, tokens, *args)
            return tokens

        def scan_fn(carry, block):
            return (body(block, carry, *args), None)

        carry, _ = nnx.scan(
            scan_fn, length=self.num_layers, in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0)
        )(tokens, self.blocks)
        return carry

    def post_dit(self, tokens: jax.Array, t: jax.Array, grid: tuple[int, int, int]) -> jax.Array:
        table = self.scale_shift_table[...]
        if t.ndim == 3:
            combined = table[None] + t[:, :, None, :]
            shift, scale = (part.squeeze(2) for part in jnp.split(combined, 2, axis=2))
        elif t.ndim == 2:
            shift, scale = jnp.split(table + t[:, None, :], 2, axis=1)
        else:
            raise WanVideoDiTConfigError(f"t must be [B,dim] or [B,S,dim], got {t.shape}")
        x = (self.norm_out(tokens.astype(jnp.float32)) * (1 + scale) + shift).astype(tokens.dtype)
        return unpatchify(self.proj_out(x), grid, self.patch_size)

    def __call__(
        self,
        latents: jax.Array,
        timestep: jax.Array,
        context: jax.Array,
        context_mask: jax.Array | None = None,
        self_attn_mask: jax.Array | None = None,
    ) -> jax.Array:
        state = self.pre_dit(latents, timestep, context, context_mask)
        if self_attn_mask is None:
            self_attn_mask = self.self_attention_mask(state.grid)
        tokens = self.run_blocks(
            state.tokens,
            state.context,
            state.t_mod,
            state.cos,
            state.sin,
            self_attn_mask,
            state.context_mask,
        )
        return self.post_dit(tokens, state.t, state.grid)
