"""Predict an action chunk from one RGB observation and the current task text."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from .codec import encode_frame, load_vae
from .text_encoder import TextEncoder


def infer(net, assets, protocol, noise):
    train = net.config["training"]
    model = net.config["model"]
    length = model["tokenizer_max_len"]
    vae = load_vae(assets.paths["vae"])
    cache_mode = protocol.get("text_cache", "disabled")
    t5 = TextEncoder(assets.paths["umt5"], length, protocol["text_device"], cache_mode)
    print(f"UMT5 bfloat16 on {t5.device}, text cache {cache_mode}", flush=True)
    dtype = jnp.bfloat16
    h, w = (train["data"]["image_preprocessing"][k] for k in ("height", "width"))
    horizon = train["horizon"]
    video = model["architecture"]["video"]
    action_noise = jnp.asarray(
        noise((1, horizon, model["architecture"]["action"]["action_dim"])), dtype
    )
    video_noise = None
    if model["variant"] == "joint":
        frames = (len(train["data"]["observation_offsets"]) - 1) // 4 + 1
        video_noise = jnp.asarray(noise((1, video["in_dim"], frames, h // 16, w // 16)), dtype)

    @jax.jit
    def sample(params, z, context, state):
        return net.bind(params).infer_action(
            first_frame_latents=z,
            noise_action=action_noise,
            context=context,
            context_mask=jnp.ones((1, length), bool),
            proprio=state,
            num_inference_steps=protocol["denoise_steps"],
            noise_video=video_noise,
        )

    def predict(params, canvas, state, instruction):
        if canvas.shape != (h, w, 3):
            raise ValueError(f"Expected an RGB canvas of size {h} by {w}")
        if canvas.dtype == np.uint8:
            pixels = jnp.asarray(canvas, dtype)
            pixels = (pixels.astype(jnp.float32) * jnp.float32(2 / 255)).astype(dtype)
            pixels = (pixels.astype(jnp.float32) - 1).astype(dtype)
        else:
            pixels = jnp.asarray(canvas * 2 - 1, dtype)
        z = encode_frame(vae, pixels.transpose(2, 0, 1)[None])
        embedding, _ = t5(instruction)
        import torch

        context = embedding.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return sample(params, z, jnp.asarray(context), jnp.asarray(state[None]))

    return predict
