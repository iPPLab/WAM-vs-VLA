import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from comparison.architecture import ExpertConfig

from .timestep_sampling import TimestepSamplingConfig


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-06
    rope_theta: float = 5000000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    depth: int = 24
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: tuple[int, ...] = (5, 11, 17)


@dataclass(frozen=True)
class VLAConfig:
    action: ExpertConfig
    text: TextConfig = field(default_factory=TextConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    action_dim: int = 7
    state_dim: int = 7
    action_horizon: int = 16
    mot_start_layer: int = 3
    prefix_attention: str = "bidirectional"
    timestep_scale: float = 1000.0
    flow_shift: float = 5.0
    training_timestep_sampling: TimestepSamplingConfig = field(default_factory=TimestepSamplingConfig)
    image_token_id: int = 151655
    gradient_checkpointing: bool = False
    remat_modules: tuple[str, ...] | None = None
    compute_dtype: str = "float32"
    text_conditioning: str = "none"
    action_rope: str = "qwen_aligned"
    action_padding_attention: bool = False
    loss_reduction: str = "valid_elements"
    timestep_loss_weighting: str = "none"
    action_precision: str = "matched_jax"

    def __post_init__(self):
        a, t, v = (self.action, self.text, self.vision)
        if (
            self.action_precision != "matched_jax"
            or self.text_conditioning != "none"
            or self.action_rope != "qwen_aligned"
        ):
            raise ValueError("Q-VLA uses Qwen-aligned RoPE with a self-attention action expert")
        if self.timestep_scale != 1000.0 or self.flow_shift != 5.0:
            raise ValueError("The paper schedule uses timestep_scale=1000 and flow_shift=5")
        if type(self.action_padding_attention) is not bool:
            raise ValueError("action_padding_attention must be a boolean")
        if self.loss_reduction not in ("valid_elements", "equal_windows"):
            raise ValueError("loss_reduction must be valid_elements or equal_windows")
        if self.timestep_loss_weighting not in ("none", "flow_match"):
            raise ValueError("timestep_loss_weighting must be none or flow_match")
        if not isinstance(self.training_timestep_sampling, TimestepSamplingConfig):
            raise ValueError("training_timestep_sampling must be a TimestepSamplingConfig")
        if self.remat_modules is not None and (
            len(set(self.remat_modules)) != len(self.remat_modules)
            or not set(self.remat_modules) <= {"vision", "text", "action"}
        ):
            raise ValueError("remat_modules must select vision, text, action without duplicates")
        if not 0 <= self.mot_start_layer <= t.num_hidden_layers - a.num_layers:
            raise ValueError(
                "MoT window must be a contiguous action.num_layers interval inside the text tower"
            )
        if a.attn_head_dim != t.head_dim:
            raise ValueError(
                "MoT requires equal head dimensions; expert hidden widths remain independent"
            )
        if min(a.num_heads, t.num_attention_heads, t.num_key_value_heads) <= 0:
            raise ValueError("Attention head counts must be positive")
        if t.num_attention_heads % t.num_key_value_heads or a.num_heads % t.num_key_value_heads:
            raise ValueError("Both experts' query heads must be divisible by text KV heads")
        if a.attn_head_dim % 2 or a.freq_dim % 2:
            raise ValueError("RoPE and timestep dimensions must be even")
        if sum(t.mrope_section) != t.head_dim // 2:
            raise ValueError("mrope_section must sum to head_dim / 2")
        if v.hidden_size % v.num_heads or v.hidden_size // v.num_heads % 4:
            raise ValueError("Vision head dimension must be divisible by four")
        if len(set(v.deepstack_visual_indexes)) != len(v.deepstack_visual_indexes):
            raise ValueError("Duplicate deepstack indices")
        if any(i < 0 or i >= v.depth for i in v.deepstack_visual_indexes):
            raise ValueError("Deepstack layer outside vision tower")
        if tuple(sorted(v.deepstack_visual_indexes)) != tuple(v.deepstack_visual_indexes):
            raise ValueError("Deepstack indices must be sorted")
        if self.prefix_attention not in ("bidirectional", "causal"):
            raise ValueError("prefix_attention must be bidirectional or causal")
        if self.compute_dtype not in ("float32", "bfloat16"):
            raise ValueError("compute_dtype must be float32 or bfloat16")
        if min(self.action_dim, self.state_dim, self.action_horizon, self.flow_shift) <= 0:
            raise ValueError("Dimensions and flow_shift must be positive")

    @property
    def layer_pairs(self):
        return tuple((self.mot_start_layer + i, i) for i in range(self.action.num_layers))

    def remat(self, module):
        return (
            self.gradient_checkpointing if self.remat_modules is None else module in self.remat_modules
        )

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        return cls.from_mapping(json.loads(Path(path).read_text()))

    @classmethod
    def from_mapping(cls, mapping):
        from copy import deepcopy

        d = deepcopy(dict(mapping))
        if "training_timestep_sampling" in d:
            d["training_timestep_sampling"] = TimestepSamplingConfig.from_mapping(
                d["training_timestep_sampling"]
            )
        if d.get("remat_modules") is not None:
            d["remat_modules"] = tuple(d["remat_modules"])
        for name, kind in (("action", ExpertConfig), ("text", TextConfig), ("vision", VisionConfig)):
            values = d.get(name, {})
            for key in ("mrope_section", "deepstack_visual_indexes"):
                if key in values:
                    values[key] = tuple(values[key])
            d[name] = kind(**values)
        return cls(**d)
