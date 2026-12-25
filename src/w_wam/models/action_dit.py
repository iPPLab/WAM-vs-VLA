from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..config import ActionDiTConfig
from ..copies import normalize_copy_lengths
from .wan.embeddings import ConditionEmbedder
from .wan.rope import precompute_freqs_1d
from .wan.transformer import REMAT_POLICIES, WanDiTBlock, WanVideoDiTConfigError

ACTION_ONLY_KEYS = frozenset(
    {"action_encoder.kernel", "action_encoder.bias", "proj_out.kernel", "proj_out.bias"}
)
ROPE_CACHE_LEN = 1024


class ActionPreState(NamedTuple):
    tokens: jax.Array
    t: jax.Array
    t_mod: jax.Array
    context: jax.Array
    context_mask: jax.Array | None
    cos: jax.Array
    sin: jax.Array


class ActionDiT(nnx.Module):
    def __init__(
        self,
        *,
        rngs: nnx.Rngs,
        action_dim: int,
        hidden_dim: int,
        ffn_dim: int,
        num_heads: int,
        head_dim: int,
        num_layers: int,
        freq_dim: int,
        text_dim: int,
        eps: float = 1e-06,
        cross_attention: bool = True,
        scan_layers: bool = False,
        remat_policy: str = "none",
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
        freqs_dtype=np.float64,
    ):
        if head_dim % 2 != 0:
            raise WanVideoDiTConfigError(f"attn_head_dim must be even for RoPE, got {head_dim}")
        if num_heads <= 0 or head_dim <= 0:
            raise WanVideoDiTConfigError(
                f"num_heads/head_dim must be positive, got {num_heads}, {head_dim}"
            )
        if remat_policy not in REMAT_POLICIES:
            raise WanVideoDiTConfigError(
                f"remat_policy must be one of {REMAT_POLICIES}, got {remat_policy!r}"
            )
        self.cross_attention = cross_attention
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.eps = eps
        self.scan_layers = scan_layers
        self.remat_policy = remat_policy
        self.dtype = dtype
        self.freqs_dtype = freqs_dtype
        self.action_encoder = nnx.Linear(
            rngs=rngs,
            in_features=action_dim,
            out_features=hidden_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )
        self.condition_embedder = ConditionEmbedder(
            rngs=rngs,
            hidden_dim=hidden_dim,
            freq_dim=freq_dim,
            text_dim=text_dim,
            param_dtype=param_dtype,
            precision=precision,
            freqs_dtype=freqs_dtype,
            cross_attention=cross_attention,
        )
        block_kwargs = dict(
            dim=hidden_dim,
            cross_attention=cross_attention,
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
        self.proj_out = nnx.Linear(
            rngs=rngs,
            in_features=hidden_dim,
            out_features=action_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=nnx.initializers.xavier_uniform(),
        )

    @classmethod
    def from_config(cls, config: ActionDiTConfig, *, rngs: nnx.Rngs, **overrides) -> "ActionDiT":
        kwargs = dict(
            action_dim=config.action_dim,
            cross_attention=config.cross_attention,
            hidden_dim=config.hidden_dim,
            ffn_dim=config.ffn_dim,
            num_heads=config.num_heads,
            head_dim=config.attn_head_dim,
            num_layers=config.num_layers,
            freq_dim=config.freq_dim,
            text_dim=config.text_dim,
            eps=config.eps,
        )
        kwargs.update(overrides)
        return cls(rngs=rngs, **kwargs)

    def rope_tables(self, seq_len: int, copy_lengths=None) -> tuple[jax.Array, jax.Array]:
        lengths = normalize_copy_lengths(copy_lengths, seq_len, "the action token count")
        longest = max(lengths)
        if longest > ROPE_CACHE_LEN:
            raise WanVideoDiTConfigError(
                f"action copy length {longest} exceeds the RoPE cache {ROPE_CACHE_LEN}"
            )
        cos, sin = precompute_freqs_1d(self.head_dim, ROPE_CACHE_LEN, freqs_dtype=self.freqs_dtype)
        if len(lengths) == 1:
            return (cos[:seq_len], sin[:seq_len])
        return (
            jnp.concatenate([cos[:length] for length in lengths], axis=0),
            jnp.concatenate([sin[:length] for length in lengths], axis=0),
        )

    def pre_dit(
        self,
        action: jax.Array,
        timestep: jax.Array,
        context: jax.Array,
        context_mask: jax.Array | None = None,
        copy_lengths=None,
    ) -> ActionPreState:
        if action.ndim != 3:
            raise WanVideoDiTConfigError(f"action must be [B, T, action_dim], got {action.shape}")
        if action.shape[2] != self.action_dim:
            raise WanVideoDiTConfigError(
                f"action last dim must be {self.action_dim}, got {action.shape[2]}"
            )
        if timestep.ndim not in (1, 2) or timestep.shape[0] != action.shape[0]:
            raise WanVideoDiTConfigError(
                f"timestep must be [B] or [B, T] matching the action batch {action.shape[0]}, got {timestep.shape}"
            )
        if timestep.ndim == 2 and timestep.shape[1] != action.shape[1]:
            raise WanVideoDiTConfigError(
                f"per-row timestep has {timestep.shape[1]} rows but the action stream has {action.shape[1]}"
            )
        if context.ndim != 3 or context.shape[0] != action.shape[0]:
            raise WanVideoDiTConfigError(
                f"context must be [B, L, D] matching the action batch, got {context.shape}"
            )
        seq_len = action.shape[1]
        tokens = self.action_encoder(action)
        t, t_mod = self.condition_embedder.embed_time(timestep)
        context_emb = self.condition_embedder.embed_text(context) if self.cross_attention else None
        expanded_mask = None
        if self.cross_attention and context_mask is not None:
            if context_mask.ndim != 2 or context_mask.shape != context.shape[:2]:
                raise WanVideoDiTConfigError(
                    f"context_mask must be [B, L] matching context {context.shape[:2]}, got {context_mask.shape}"
                )
            expanded_mask = jnp.broadcast_to(
                context_mask[:, None, :], (context_mask.shape[0], seq_len, context_mask.shape[1])
            )
        cos, sin = self.rope_tables(seq_len, copy_lengths)
        return ActionPreState(
            tokens=tokens,
            t=t,
            t_mod=t_mod,
            context=None if context_emb is None else context_emb.astype(tokens.dtype),
            context_mask=expanded_mask,
            cos=cos,
            sin=sin,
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

    def post_dit(self, tokens: jax.Array) -> jax.Array:
        return self.proj_out(tokens)

    def __call__(
        self,
        action: jax.Array,
        timestep: jax.Array,
        context: jax.Array,
        context_mask: jax.Array | None = None,
        self_attn_mask: jax.Array | None = None,
    ) -> jax.Array:
        state = self.pre_dit(action, timestep, context, context_mask)
        tokens = self.run_blocks(
            state.tokens,
            state.context,
            state.t_mod,
            state.cos,
            state.sin,
            self_attn_mask,
            state.context_mask,
        )
        return self.post_dit(tokens)
