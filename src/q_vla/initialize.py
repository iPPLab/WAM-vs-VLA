from pathlib import Path

import numpy as np
from safetensors import safe_open

from comparison.initialize import initialize_expert

from .checkpoints.schema import parameter_shapes
from .factory import training_model_config


def prepare(config, paths):
    c = training_model_config(config)
    shapes = parameter_shapes(c)
    opts = config["model"]
    params = {}
    for shard in sorted(Path(paths["qwen"]).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                name = key.removeprefix("model.")
                if not name.startswith(("language_model.", "visual.")):
                    continue
                if name in params:
                    raise ValueError(f"Duplicate tensor {name}")
                value = f.get_tensor(key)
                if name == "visual.patch_embed.proj.weight":
                    value = value.flatten(1)
                params[name] = value.float().numpy()
    expert, state = initialize_expert(
        c.action,
        c.action_dim,
        False,
        c.state_dim,
        c.text.hidden_size,
        opts["action_init_seed"],
        opts["action_head_init"],
    )
    for prefix, group in [("action_expert.", expert), ("state_proj.", state)]:
        params.update({prefix + k: v.numpy() for k, v in group.items()})
    if params.keys() != shapes.keys():
        raise ValueError(f"Checkpoint key mismatch: {sorted(params.keys() ^ shapes.keys())[:10]}")
    for key, shape in shapes.items():
        if params[key].shape != shape or not np.isfinite(params[key]).all():
            raise ValueError(f"Invalid tensor {key}")
    return params
