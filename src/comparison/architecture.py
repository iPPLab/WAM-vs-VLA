"""Action-expert dimensions common to the two policies."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class ExpertConfig:
    hidden_dim: int
    ffn_dim: int
    num_layers: int
    num_heads: int
    attn_head_dim: int
    text_dim: int
    freq_dim: int
    eps: float

    def __post_init__(self):
        for field in fields(ExpertConfig):
            value = getattr(self, field.name)
            if field.name != "eps" and (type(value) is not int or value <= 0):
                raise ValueError(f"expert.{field.name} must be a positive integer")
        if self.eps <= 0 or self.freq_dim % 2 or self.attn_head_dim % 2:
            raise ValueError("Expert requires positive eps and even timestep and attention dimensions")

    @property
    def attn_inner_dim(self):
        return self.num_heads * self.attn_head_dim

    def validate_backbone(self, family, architecture, policy):
        if family == "w-wam":
            video = architecture["video"]
            for key in ("num_layers", "num_heads", "attn_head_dim", "text_dim"):
                if getattr(self, key) != video[key]:
                    raise ValueError(f"expert.{key} must match Wan video.{key} ({video[key]})")
        else:
            text = architecture["text"]
            start = policy["start_layer"]
            if type(start) is not int or not 0 <= start <= text["num_hidden_layers"] - self.num_layers:
                raise ValueError("start_layer and expert.num_layers must fit inside the Qwen backbone")
            if self.attn_head_dim != text["head_dim"] or self.num_heads % text["num_key_value_heads"]:
                raise ValueError(
                    "Expert head width must match Qwen and the number of expert heads must be a multiple of the KV head count"
                )
