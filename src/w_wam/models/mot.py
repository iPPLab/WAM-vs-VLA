from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from comparison.action import ActionBlock
from comparison.expert import dot_product_attention

from ..config import ModelConfig
from ..copies import normalize_copy_lengths
from . import sharding
from .action_dit import ActionDiT, ActionPreState
from .wan.transformer import (
    REMAT_POLICIES,
    VideoPreState,
    WanDiTBlock,
    WanVideoDiT,
    video_self_attention_mask_numpy,
)


class MoTError(ValueError):
    pass


class VideoKVCache(NamedTuple):
    k: jax.Array
    v: jax.Array


def build_mot_attention_mask(
    video_tokens: int,
    action_tokens: int,
    tokens_per_frame: int,
    copy_lengths=None,
    *,
    variant: str = "uncond",
) -> jax.Array:
    if variant not in ("uncond", "joint"):
        raise MoTError("variant must be 'uncond' or 'joint'")
    if video_tokens <= 0 or action_tokens <= 0 or tokens_per_frame <= 0:
        raise MoTError(
            f"token counts must be positive, got Sv={video_tokens}, Sa={action_tokens}, tokens_per_frame={tokens_per_frame}"
        )
    if video_tokens % tokens_per_frame != 0:
        raise MoTError(
            f"Sv={video_tokens} is not a whole number of frames of {tokens_per_frame} tokens"
        )
    lengths = normalize_copy_lengths(copy_lengths, action_tokens, "the action token count")
    total = video_tokens + action_tokens
    mask = np.zeros((total, total), dtype=bool)
    mask[:video_tokens, :video_tokens] = video_self_attention_mask_numpy(
        tokens_per_frame, video_tokens // tokens_per_frame
    )
    offset = video_tokens
    for length in lengths:
        mask[offset : offset + length, offset : offset + length] = True
        offset += length
    visible_video = video_tokens if variant == "joint" else min(tokens_per_frame, video_tokens)
    mask[video_tokens:, :visible_video] = True
    return jnp.asarray(mask)


def bind_action(block: WanDiTBlock, state: ActionPreState) -> ActionBlock:
    def cross_attention(x):
        context_query = block.norm2(x.astype(jnp.float32)).astype(x.dtype)
        return block.attn2(context_query, state.context, state.context_mask)

    return ActionBlock(
        table=block.adaln_scale_shift_table[...],
        norm_attention=block.norm1,
        project_qkv=lambda x: block.attn1.project_qkv(x, state.cos, state.sin),
        project_out=block.attn1.project_out,
        norm_ffn=block.norm3,
        ffn_in=block.ffn.act_fn.proj,
        ffn_out=block.ffn.proj_out,
        cross_attention=cross_attention if block.attn2 is not None else None,
        precision=block.attn1.precision,
    )


class MoT(nnx.Module):
    def __init__(self, *, video: WanVideoDiT, action: ActionDiT, remat_policy: str = "none"):
        if action.num_heads != video.num_heads:
            raise MoTError(
                f"the experts must share num_heads for mixed attention: {video.num_heads} vs {action.num_heads}"
            )
        if action.head_dim != video.head_dim:
            raise MoTError(
                f"the experts must share attn_head_dim: {video.head_dim} vs {action.head_dim}"
            )
        if action.num_layers != video.num_layers:
            raise MoTError(
                f"the experts must share num_layers: {video.num_layers} vs {action.num_layers}"
            )
        if bool(video.scan_layers) != bool(action.scan_layers):
            raise MoTError(
                f"both experts must use the same layer layout, got video scan_layers={video.scan_layers} and action scan_layers={action.scan_layers}"
            )
        if remat_policy not in REMAT_POLICIES:
            raise MoTError(f"remat_policy must be one of {REMAT_POLICIES}, got {remat_policy!r}")
        self.video = video
        self.action = action
        self.num_layers = video.num_layers
        self.num_heads = video.num_heads
        self.head_dim = video.head_dim
        self.scan_layers = bool(video.scan_layers)
        self.remat_policy = remat_policy

    @classmethod
    def from_config(cls, config: ModelConfig, *, rngs: nnx.Rngs, **overrides) -> "MoT":
        remat_policy = overrides.pop("remat_policy", "none")
        return cls(
            video=WanVideoDiT.from_config(config.video_dit_config, rngs=rngs, **overrides),
            action=ActionDiT.from_config(config.action_dit_config, rngs=rngs, **overrides),
            remat_policy=remat_policy,
        )

    def _layer(
        self,
        video_block: WanDiTBlock,
        action_block: WanDiTBlock,
        video_tokens: jax.Array,
        action_tokens: jax.Array,
        video_state: VideoPreState,
        action_state: ActionPreState,
        attention_mask: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array]:
        video_tokens = sharding.shard_activation(video_tokens)
        action_tokens = sharding.shard_activation(action_tokens)
        (video_q, video_k, video_v), video_gates = video_block.pre_attention(
            video_tokens, video_state.t_mod, video_state.cos, video_state.sin
        )
        expert = bind_action(action_block, action_state)
        action_out, video_rows = expert(
            action_tokens,
            action_state.t_mod,
            video_k,
            video_v,
            attention_mask,
            prefix_q=video_q,
            shard=sharding.shard_activation,
        )
        video_out = video_block.post_attention(
            video_tokens, video_rows, video_gates, video_state.context, video_state.context_mask
        )
        return (sharding.shard_activation(video_out), sharding.shard_activation(action_out))

    @staticmethod
    def _pin_states(video_state, action_state):
        video_state = video_state._replace(
            t_mod=sharding.shard_activation(video_state.t_mod),
            context=sharding.shard_activation(video_state.context),
            context_mask=None
            if video_state.context_mask is None
            else sharding.shard_activation(video_state.context_mask),
        )
        action_state = action_state._replace(
            t_mod=sharding.shard_activation(action_state.t_mod),
            context=None
            if action_state.context is None
            else sharding.shard_activation(action_state.context),
            context_mask=None
            if action_state.context_mask is None
            else sharding.shard_activation(action_state.context_mask),
        )
        return (video_state, action_state)

    def _layer_body(self):

        def body(
            video_block, action_block, video_tokens, action_tokens, video_state, action_state, mask
        ):
            return self._layer(
                video_block, action_block, video_tokens, action_tokens, video_state, action_state, mask
            )

        if self.remat_policy == "full":
            return nnx.remat(body, prevent_cse=not self.scan_layers, policy=None)
        return body

    def __call__(
        self,
        video_state: VideoPreState,
        action_state: ActionPreState,
        attention_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        video_tokens = video_state.tokens
        action_tokens = action_state.tokens
        if video_tokens.shape[0] != action_tokens.shape[0]:
            raise MoTError(
                f"the two experts must share a batch: {video_tokens.shape[0]} vs {action_tokens.shape[0]}"
            )
        total = video_tokens.shape[1] + action_tokens.shape[1]
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != (total, total):
                raise MoTError(
                    f"attention_mask must be [{total}, {total}] (Sv+Sa square), got {attention_mask.shape}"
                )
        video_state, action_state = self._pin_states(video_state, action_state)
        body = self._layer_body()
        if not self.scan_layers:
            for video_block, action_block in zip(self.video.blocks, self.action.blocks):
                video_tokens, action_tokens = body(
                    video_block,
                    action_block,
                    video_tokens,
                    action_tokens,
                    video_state,
                    action_state,
                    attention_mask,
                )
            return (video_tokens, action_tokens)

        def scan_fn(carry, blocks):
            video_block, action_block = blocks
            tokens = body(
                video_block, action_block, carry[0], carry[1], video_state, action_state, attention_mask
            )
            return (tokens, None)

        carry, _ = nnx.scan(
            scan_fn, length=self.num_layers, in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0)
        )((video_tokens, action_tokens), (self.video.blocks, self.action.blocks))
        return carry

    def forward_states(
        self,
        video_state: VideoPreState,
        action_state: ActionPreState,
        attention_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        video_tokens, action_tokens = self(video_state, action_state, attention_mask)
        return (
            self.video.post_dit(video_tokens, video_state.t, video_state.grid),
            self.action.post_dit(action_tokens),
        )

    def _merge_heads(self, x: jax.Array) -> jax.Array:
        """[B, S, num_heads, head_dim] -> [B, S, num_heads*head_dim]."""
        return x.reshape(*x.shape[:-2], self.num_heads * self.head_dim)

    def _split_heads(self, x: jax.Array) -> jax.Array:
        """[B, S, num_heads*head_dim] -> [B, S, num_heads, head_dim]."""
        return x.reshape(*x.shape[:-1], self.num_heads, self.head_dim)

    def prefill_video_cache(
        self, video_state: VideoPreState, video_attention_mask: jax.Array | None = None
    ) -> VideoKVCache:
        tokens = video_state.tokens
        video_tokens = tokens.shape[1]
        if video_attention_mask is not None:
            if video_attention_mask.ndim != 2 or video_attention_mask.shape != (
                video_tokens,
                video_tokens,
            ):
                raise MoTError(
                    f"video_attention_mask must be the square [{video_tokens}, {video_tokens}] video block of the joint mask, got {video_attention_mask.shape}"
                )

        def body(block: WanDiTBlock, x: jax.Array):
            (query, key, value), gates = block.pre_attention(
                x, video_state.t_mod, video_state.cos, video_state.sin
            )
            mixed = dot_product_attention(
                query, key, value, video_attention_mask, precision=block.attn1.precision
            )
            updated = block.post_attention(
                x, mixed, gates, video_state.context, video_state.context_mask
            )
            return (updated, (self._merge_heads(key), self._merge_heads(value)))

        if not self.scan_layers:
            keys, values = ([], [])
            for block in self.video.blocks:
                tokens, (key, value) = body(block, tokens)
                keys.append(key)
                values.append(value)
            return VideoKVCache(k=jnp.stack(keys, axis=0), v=jnp.stack(values, axis=0))

        def scan_fn(carry, block):
            return body(block, carry)

        _, (keys, values) = nnx.scan(
            scan_fn, length=self.num_layers, in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0)
        )(tokens, self.video.blocks)
        return VideoKVCache(k=keys, v=values)

    def forward_action_with_video_cache(
        self,
        action_state: ActionPreState,
        cache: VideoKVCache,
        attention_mask: jax.Array,
        video_seq_len: int,
    ) -> jax.Array:
        tokens = action_state.tokens
        action_seq_len = tokens.shape[1]
        total = int(video_seq_len) + action_seq_len
        if cache.k.shape[0] != self.num_layers or cache.v.shape[0] != self.num_layers:
            raise MoTError(
                f"the cache must carry {self.num_layers} layers, got k={cache.k.shape[0]} v={cache.v.shape[0]}"
            )
        if cache.k.shape[2] != video_seq_len or cache.v.shape[2] != video_seq_len:
            raise MoTError(
                f"cached K/V cover {cache.k.shape[2]}/{cache.v.shape[2]} video tokens but video_seq_len={video_seq_len}"
            )
        if cache.k.shape[1] != tokens.shape[0]:
            raise MoTError(
                f"the cache was prefilled for batch {cache.k.shape[1]} but the action tokens are batch {tokens.shape[0]}"
            )
        if attention_mask.ndim != 2 or attention_mask.shape != (total, total):
            raise MoTError(
                f"attention_mask must be the full joint [{total}, {total}] mask, got {attention_mask.shape}"
            )
        action_rows = attention_mask[video_seq_len:total, :total]

        def body(block: WanDiTBlock, x: jax.Array, cached_k: jax.Array, cached_v: jax.Array):
            expert = bind_action(block, action_state)
            actions, _ = expert(
                x,
                action_state.t_mod,
                self._split_heads(cached_k),
                self._split_heads(cached_v),
                action_rows,
            )
            return actions

        if not self.scan_layers:
            for index, block in enumerate(self.action.blocks):
                tokens = body(block, tokens, cache.k[index], cache.v[index])
            return tokens

        def scan_fn(carry, layer):
            block, cached_k, cached_v = layer
            return (body(block, carry, cached_k, cached_v), None)

        carry, _ = nnx.scan(
            scan_fn, length=self.num_layers, in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0)
        )(tokens, (self.action.blocks, cache.k, cache.v))
        return carry
