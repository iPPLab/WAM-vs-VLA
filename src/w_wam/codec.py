"""Frozen Wan2.2 image and video encoder."""

import jax
import jax.numpy as jnp
from flax import nnx

from .models.wan.vae import Wan22VaeConfig, WanVAE38
from .vae_initialization import convert_native_vae


def load_vae(path, dtype=jnp.bfloat16):
    import torch

    config = Wan22VaeConfig()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        weights = load_file(path)
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    params = convert_native_vae(weights, config)
    abstract = nnx.eval_shape(lambda: WanVAE38(config, nnx.Rngs(0), dtype=dtype, weights_dtype=dtype))
    graph, state = nnx.split(abstract)
    mesh = jax.sharding.get_mesh()
    layout = None if mesh.empty else jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    nnx.replace_by_pure_dict(
        state, jax.tree.map(lambda x: jnp.asarray(x, dtype, device=layout), params)
    )
    return nnx.merge(graph, state)


@nnx.jit
def encode_video(vae, pixels):
    return vae.encode(pixels, normalize=True, channels_first=True).astype(jnp.float32)


@nnx.jit
def encode_frame(vae, pixels):
    return vae.encode_frame(pixels, normalize=True, channels_first=True)
