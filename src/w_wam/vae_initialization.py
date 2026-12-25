import re

import numpy as np
from flax import nnx

from .models.wan.vae import Wan22VaeConfig, WanVAE38


def native_key(path, config):
    key = ".".join(map(str, path))
    key = re.sub("^(encoder|decoder)\\.conv_in", "\\1.conv1", key)
    key = re.sub("^(encoder|decoder)\\.conv_out", "\\1.head.2", key)
    key = re.sub("^(encoder|decoder)\\.norm_out", "\\1.head.0", key)
    key = key.replace("post_quant_conv", "conv2").replace("quant_conv", "conv1")
    key = key.replace(".mid_block.resnets.0", ".middle.0")
    key = key.replace(".mid_block.resnets.1", ".middle.2")
    key = key.replace(".mid_block.attentions.0", ".middle.1")
    key = re.sub("\\.down_blocks\\.(\\d+)\\.resnets\\.(\\d+)", ".downsamples.\\1.downsamples.\\2", key)
    key = re.sub("\\.up_blocks\\.(\\d+)\\.resnets\\.(\\d+)", ".upsamples.\\1.upsamples.\\2", key)
    key = re.sub(
        "\\.down_blocks\\.(\\d+)\\.downsampler",
        lambda m: f".downsamples.{m[1]}.downsamples.{config.num_res_blocks}",
        key,
    )
    key = re.sub(
        "\\.up_blocks\\.(\\d+)\\.upsampler",
        lambda m: f".upsamples.{m[1]}.upsamples.{config.num_res_blocks + 1}",
        key,
    )
    residual = re.match("(.+\\.(?:middle\\.[02]|(?:downsamples|upsamples)\\.\\d+))\\.(.+)", key)
    if residual:
        stem, suffix = residual.groups()
        for old, new in (
            ("norm1", "residual.0"),
            ("norm2", "residual.3"),
            ("conv1", "residual.2"),
            ("conv2", "residual.6"),
            ("conv_shortcut", "shortcut"),
        ):
            if suffix.startswith(old + "."):
                key = stem + "." + new + suffix[len(old) :]
                break
    key = key.replace(".resample.layers.", ".resample.")
    key = key.replace(".conv.kernel", ".weight").replace(".conv.bias", ".bias")
    if key.endswith(".kernel"):
        key = key[: -len(".kernel")] + ".weight"
    return key


def convert_native_vae(tensors, config=None):
    """All source tensors must map exactly once, with finite values and exact shapes."""
    config = config or Wan22VaeConfig()
    model = nnx.eval_shape(lambda: WanVAE38(config, nnx.Rngs(0)))
    template = nnx.state(model, nnx.Param)
    entries, used = ([], set())
    for path, variable in nnx.to_flat_state(template):
        source = native_key(path, config)
        if source in used:
            raise ValueError(f"duplicate native VAE mapping: {source}")
        used.add(source)
        array = tensors[source].detach().cpu().float().numpy()
        if path[-1] == "gamma":
            array = array.reshape(-1)
        elif path[-1] == "kernel":
            if array.ndim == 5:
                array = array.transpose(2, 3, 4, 1, 0)
            elif array.ndim == 4:
                array = array.transpose(2, 3, 1, 0)
            else:
                raise ValueError(f"unexpected convolution rank: {source} {array.shape}")
        if array.shape != variable.shape or not np.isfinite(array).all():
            raise ValueError(f"invalid VAE tensor: {source} {array.shape}, expected {variable.shape}")
        entries.append((path, variable.replace(np.ascontiguousarray(array))))
    if used != set(tensors):
        raise ValueError(f"unmapped native VAE tensors: {set(tensors) - used}")
    return nnx.to_pure_dict(nnx.from_flat_state(entries))
