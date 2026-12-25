import jax.numpy as jnp

from .codec import encode_video, load_vae
from .data.windows import WWAMData
from .factory import merge_model, split_model
from .initialize import prepare
from .objective import loss_details


class Backend:
    def __init__(self, config):
        self.config = config
        self.graph, self.template, self.shapes = split_model(config)

    def bind(self, params):
        return merge_model(self.graph, self.template, params)

    def initialize(self, assets):
        return prepare(self.config, assets.paths)

    def dataset(self, assets):
        return WWAMData(self.config, assets)

    def encoder(self, assets):
        t = self.config["training"]
        dtype = getattr(jnp, t["compute_dtype"])
        vae = load_vae(assets.paths["vae"], dtype)

        def encode(batch):
            batch = dict(batch)
            batch["latents"] = encode_video(vae, batch.pop("pixels").astype(dtype))
            if t["conditioning_dtype"] == "compute":
                batch["context"] = batch["context"].astype(dtype)
            return batch

        return encode

    def batch(self, data, assets, step, part):
        n = self.config["training"]["micro_batch"]
        return data.training_batch(step, assets.batch_positions(n) + part * n)

    def objective(self, params, batch, rng):
        result = loss_details(self.bind(params), batch)
        return result["loss_sum"], result["count"]

    def validation_sums(self, params, batch):
        result = loss_details(self.bind(params), batch)
        weights = result["sample_weight"]
        return dict(
            loss=result["loss_sum"],
            count=result["count"],
            action_loss=(result["weighted_action"] * weights).sum(),
            video_loss=(result["weighted_video"] * weights).sum(),
        )
