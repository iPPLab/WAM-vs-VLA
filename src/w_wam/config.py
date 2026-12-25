from dataclasses import dataclass

from comparison.architecture import ExpertConfig


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class VideoDiTConfig:
    has_image_input: bool
    patch_size: tuple[int, int, int]
    in_dim: int
    hidden_dim: int
    ffn_dim: int
    freq_dim: int
    text_dim: int
    out_dim: int
    num_heads: int
    attn_head_dim: int
    num_layers: int
    eps: float
    seperated_timestep: bool
    require_clip_embedding: bool
    require_vae_embedding: bool
    fuse_vae_embedding_in_latents: bool
    video_attention_mask_mode: str
    action_conditioned: bool
    action_dim: int
    action_group_causal_mask_mode: str

    @property
    def attn_inner_dim(self) -> int:
        return self.num_heads * self.attn_head_dim


@dataclass(frozen=True)
class ActionDiTConfig(ExpertConfig):
    action_dim: int
    cross_attention: bool


@dataclass(frozen=True)
class SchedulerConfig:
    train_shift: float
    infer_shift: float
    num_train_timesteps: int


@dataclass(frozen=True)
class LossConfig:
    lambda_video: float
    lambda_action: float


@dataclass(frozen=True)
class ModelConfig:
    tokenizer_max_len: int
    proprio_dim: int
    video_dit_config: VideoDiTConfig
    action_dit_config: ActionDiTConfig
    video_scheduler: SchedulerConfig
    action_scheduler: SchedulerConfig
    loss: LossConfig
    variant: str = "uncond"

    def __post_init__(self) -> None:
        if self.variant not in ("uncond", "joint"):
            raise ConfigError("model.variant must be 'uncond' or 'joint'")
        if self.variant == "joint" and self.video_dit_config.action_conditioned:
            raise ConfigError("joint requires video.action_conditioned=false")
