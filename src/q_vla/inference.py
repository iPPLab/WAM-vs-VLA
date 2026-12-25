"""Use the same image grid and token budget as the training processor."""

from dataclasses import replace

import jax
import jax.numpy as jnp
from transformers import AutoProcessor

from .data.image_transforms import ImageTransforms
from .data.processing import from_processor, stack_batch
from .data.raw import process_record


def infer(net, assets, protocol, noise):
    c = replace(net.model, gradient_checkpointing=False, remat_modules=())
    net.model = c
    data = net.config["training"]["data"]
    opts = data["image_preprocessing"]
    processor = AutoProcessor.from_pretrained(assets.paths["qwen"], local_files_only=True)
    if opts.get("normalization") == "symmetric_rgb":
        processor.image_processor.image_mean = [0.5] * 3
        processor.image_processor.image_std = [0.5] * 3
        processor.image_processor.do_normalize = True
    transforms = ImageTransforms(
        opts,
        data["camera_roles"],
        c.vision,
        max_patches=data["max_patches"],
        max_tokens=data["max_tokens"],
    )
    initial = jnp.asarray(noise((1, c.action_horizon, c.action_dim)))

    @jax.jit
    def sample(params, batch):
        return net.bind(params).sample_actions(
            batch,
            jax.random.key(protocol["noise_seed"]),
            noise=initial,
            num_steps=protocol["denoise_steps"],
        )

    def predict(params, canvas, state, instruction):
        raw = process_record(
            processor,
            {"prompt": instruction},
            ".",
            decoded_images=[canvas],
            camera_roles=transforms.output_roles,
            resize_images=False,
            rescale_images=canvas.dtype.name == "uint8",
        )
        transforms.validate_processed(raw, c.vision)
        row = from_processor(raw, state, c, data["max_tokens"], data["max_patches"])
        return sample(params, stack_batch([row]))

    return predict
