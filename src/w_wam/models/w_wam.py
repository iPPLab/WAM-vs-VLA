from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

from comparison import flow_match

from ..config import ModelConfig
from .action_dit import ActionPreState
from .mot import MoT, build_mot_attention_mask
from .wan.transformer import VideoPreState

REQUIRED_BATCH_KEYS = ("latents", "action", "proprio", "context", "context_mask")
OPTIONAL_BATCH_KEYS = ("image_is_pad", "action_is_pad")


class WWAMError(ValueError):
    pass


class TrainingInputs(NamedTuple):
    latents: jax.Array
    action: jax.Array
    context: jax.Array
    context_mask: jax.Array
    image_is_pad: jax.Array | None
    action_is_pad: jax.Array | None


class WWAM(nnx.Module):
    def __init__(
        self,
        config: ModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        **overrides,
    ):
        self.config = config
        self.mot = MoT.from_config(config, rngs=rngs, dtype=dtype, param_dtype=param_dtype, **overrides)
        self.proprio_encoder = nnx.Linear(
            rngs=rngs,
            in_features=config.proprio_dim,
            out_features=config.video_dit_config.text_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=nnx.initializers.xavier_uniform(),
        )
        self.tokens_per_frame: int | None = None

    def append_proprio(
        self, context: jax.Array, context_mask: jax.Array, proprio: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        if proprio.ndim != 2:
            raise WWAMError(f"proprio must be [B, D] at this point, got {proprio.shape}")
        if proprio.shape[1] != self.config.proprio_dim:
            raise WWAMError(
                f"proprio last dim must be {self.config.proprio_dim}, got {proprio.shape[1]}"
            )
        token = self.proprio_encoder(proprio.astype(context.dtype))[:, None, :].astype(context.dtype)
        ones = jnp.ones((context_mask.shape[0], 1), dtype=context_mask.dtype)
        return (
            jnp.concatenate([context, token], axis=1),
            jnp.concatenate([context_mask, ones], axis=1),
        )

    def build_inputs(self, batch: dict[str, jax.Array]) -> TrainingInputs:
        missing = [key for key in REQUIRED_BATCH_KEYS if key not in batch]
        if missing:
            raise WWAMError(f"batch is missing {missing}; required: {list(REQUIRED_BATCH_KEYS)}")
        unknown = sorted(set(batch) - set(REQUIRED_BATCH_KEYS) - set(OPTIONAL_BATCH_KEYS))
        if unknown:
            raise WWAMError(
                f"batch has unknown key(s) {unknown}; known: {list(REQUIRED_BATCH_KEYS + OPTIONAL_BATCH_KEYS)}"
            )
        latents, action = (batch["latents"], batch["action"])
        context, context_mask, proprio = (batch["context"], batch["context_mask"], batch["proprio"])
        if latents.ndim != 5:
            raise WWAMError(f"latents must be [B, C, T_l, H_l, W_l], got {latents.shape}")
        if action.ndim != 3:
            raise WWAMError(f"action must be [B, Sa, action_dim], got {action.shape}")
        if proprio.ndim != 3:
            raise WWAMError(f"proprio must be [B, T, proprio_dim], got {proprio.shape}")
        batch_size = latents.shape[0]
        for name, array in (("action", action), ("proprio", proprio), ("context", context)):
            if array.shape[0] != batch_size:
                raise WWAMError(f"{name} batch {array.shape[0]} != latents batch {batch_size}")
        if context.ndim != 3 or context_mask.ndim != 2 or context_mask.shape != context.shape[:2]:
            raise WWAMError(
                f"context/context_mask must be [B,L,D]/[B,L], got {context.shape} / {context_mask.shape}"
            )
        context, context_mask = self.append_proprio(context, context_mask, proprio[:, 0, :])
        return TrainingInputs(
            latents=latents,
            action=action,
            context=context,
            context_mask=context_mask,
            image_is_pad=batch.get("image_is_pad"),
            action_is_pad=batch.get("action_is_pad"),
        )

    def attention_mask(
        self, video_state: VideoPreState, action_state: ActionPreState, copy_lengths=None
    ) -> jax.Array:
        return build_mot_attention_mask(
            video_state.tokens.shape[1],
            action_state.tokens.shape[1],
            video_state.tokens_per_frame,
            copy_lengths,
            variant=self.config.variant,
        )

    def predict(
        self,
        noisy_latents: jax.Array,
        noisy_action: jax.Array,
        t_video: jax.Array,
        t_action: jax.Array,
        context: jax.Array,
        context_mask: jax.Array,
        copy_lengths=None,
    ) -> tuple[jax.Array, jax.Array]:
        video_state = self.mot.video.pre_dit(noisy_latents, t_video, context, context_mask)
        action_state = self.mot.action.pre_dit(
            noisy_action, t_action, context, context_mask, copy_lengths
        )
        if self.tokens_per_frame is not None and video_state.tokens_per_frame != self.tokens_per_frame:
            raise WWAMError(
                f"latents imply {video_state.tokens_per_frame} tokens/frame but the config says {self.tokens_per_frame}"
            )
        return self.mot.forward_states(
            video_state, action_state, self.attention_mask(video_state, action_state, copy_lengths)
        )

    def denoise_joint(
        self,
        *,
        first_frame_latents: jax.Array,
        noise_video: jax.Array,
        noise_action: jax.Array,
        context: jax.Array,
        context_mask: jax.Array,
        proprio: jax.Array | None = None,
        num_inference_steps: int = 10,
        sigma_shift: float | None = None,
    ) -> dict[str, jax.Array]:
        if proprio is not None:
            context, context_mask = self.append_proprio(context, context_mask, proprio)
        if first_frame_latents.shape[2] != 1:
            raise WWAMError(
                f"first_frame_latents must have exactly one latent frame, got {first_frame_latents.shape}"
            )
        if self.config.variant == "joint":
            if (
                noise_video.ndim != 5
                or noise_video.shape[2] <= 1
                or noise_video[:, :, :1].shape != first_frame_latents.shape
                or (noise_action.shape[0] != noise_video.shape[0])
            ):
                raise WWAMError("joint requires matching video noise with future latent frames")
        video_cfg, action_cfg = (self.config.video_scheduler, self.config.action_scheduler)
        shift_v = video_cfg.infer_shift if sigma_shift is None else sigma_shift
        shift_a = action_cfg.infer_shift if sigma_shift is None else sigma_shift
        t_video_all, delta_video_all = flow_match.build_inference_schedule(
            num_inference_steps, shift_v, video_cfg.num_train_timesteps
        )
        t_action_all, delta_action_all = flow_match.build_inference_schedule(
            num_inference_steps, shift_a, action_cfg.num_train_timesteps
        )
        batch = noise_video.shape[0]
        latents_video = noise_video.at[:, :, 0:1].set(first_frame_latents)
        latents_action = noise_action
        for index in range(num_inference_steps):
            t_video = jnp.broadcast_to(t_video_all[index], (batch,))
            t_action = jnp.broadcast_to(t_action_all[index], (batch,))
            pred_video, pred_action = self.predict(
                latents_video, latents_action, t_video, t_action, context, context_mask
            )
            latents_video = flow_match.step(pred_video, delta_video_all[index], latents_video)
            latents_action = flow_match.step(pred_action, delta_action_all[index], latents_action)
            latents_video = latents_video.at[:, :, 0:1].set(first_frame_latents)
        return {"action": latents_action, "latents_video": latents_video}

    def denoise_action(
        self,
        *,
        first_frame_latents: jax.Array,
        noise_action: jax.Array,
        context: jax.Array,
        context_mask: jax.Array,
        proprio: jax.Array | None = None,
        num_inference_steps: int = 10,
        sigma_shift: float | None = None,
    ) -> jax.Array:
        if self.config.variant == "joint":
            raise WWAMError("joint requires denoise_joint, or infer_action with noise_video")
        if proprio is not None:
            context, context_mask = self.append_proprio(context, context_mask, proprio)
        action_cfg = self.config.action_scheduler
        shift = action_cfg.infer_shift if sigma_shift is None else sigma_shift
        timesteps, deltas = flow_match.build_inference_schedule(
            num_inference_steps, shift, action_cfg.num_train_timesteps
        )
        batch = noise_action.shape[0]
        latents_action = noise_action
        t_video = jnp.zeros((batch,), jnp.float32)
        for index in range(num_inference_steps):
            _, pred_action = self.predict(
                first_frame_latents,
                latents_action,
                t_video,
                jnp.broadcast_to(timesteps[index], (batch,)),
                context,
                context_mask,
            )
            latents_action = flow_match.step(pred_action, deltas[index], latents_action)
        return latents_action

    def infer_action(
        self,
        *,
        first_frame_latents: jax.Array,
        noise_action: jax.Array,
        context: jax.Array,
        context_mask: jax.Array,
        proprio: jax.Array | None = None,
        num_inference_steps: int = 10,
        sigma_shift: float | None = None,
        noise_video: jax.Array | None = None,
    ) -> jax.Array:
        if self.config.variant == "joint":
            if noise_video is None:
                raise WWAMError(
                    "joint infer_action requires noise_video; first-frame cache is invalid"
                )
            return self.denoise_joint(
                first_frame_latents=first_frame_latents,
                noise_video=noise_video,
                noise_action=noise_action,
                context=context,
                context_mask=context_mask,
                proprio=proprio,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
            )["action"]
        if noise_video is not None:
            raise WWAMError("noise_video is only accepted by joint infer_action")
        if proprio is not None:
            context, context_mask = self.append_proprio(context, context_mask, proprio)
        if first_frame_latents.ndim != 5 or first_frame_latents.shape[2] != 1:
            raise WWAMError(
                f"first_frame_latents must be [B, C, 1, H_l, W_l] — one encoded observation, got {first_frame_latents.shape}"
            )
        if noise_action.ndim != 3 or noise_action.shape[0] != first_frame_latents.shape[0]:
            raise WWAMError(
                f"noise_action must be [B, Sa, action_dim] matching the latent batch {first_frame_latents.shape[0]}, got {noise_action.shape}"
            )
        action_cfg = self.config.action_scheduler
        shift = action_cfg.infer_shift if sigma_shift is None else sigma_shift
        timesteps, deltas = flow_match.build_inference_schedule(
            num_inference_steps, shift, action_cfg.num_train_timesteps
        )
        batch = noise_action.shape[0]
        video_state = self.mot.video.pre_dit(
            first_frame_latents, jnp.zeros((batch,), jnp.float32), context, context_mask
        )
        video_seq_len = video_state.tokens.shape[1]
        if video_seq_len != video_state.tokens_per_frame:
            raise WWAMError(
                f"the prefill must see exactly one latent frame: {video_seq_len} tokens for {video_state.tokens_per_frame} tokens/frame"
            )
        attention_mask = build_mot_attention_mask(
            video_seq_len, noise_action.shape[1], video_state.tokens_per_frame
        )
        cache = self.mot.prefill_video_cache(
            video_state, attention_mask[:video_seq_len, :video_seq_len]
        )
        latents_action = noise_action
        for index in range(num_inference_steps):
            action_state = self.mot.action.pre_dit(
                latents_action, jnp.broadcast_to(timesteps[index], (batch,)), context, context_mask
            )
            tokens = self.mot.forward_action_with_video_cache(
                action_state, cache, attention_mask, video_seq_len
            )
            pred_action = self.mot.action.post_dit(tokens)
            latents_action = flow_match.step(pred_action, deltas[index], latents_action)
        return latents_action
