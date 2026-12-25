import jax
import jax.numpy as jnp

from .checkpoints.schema import parameter_shapes
from .data.windows import QVLAData
from .factory import training_model_config
from .initialize import prepare
from .model.model import QVLA


class Backend:
    def __init__(self, config):
        self.config = config
        self.model = training_model_config(config)
        self.shapes = {
            k: jax.ShapeDtypeStruct(s, jnp.float32) for k, s in parameter_shapes(self.model).items()
        }

    def bind(self, params):
        return QVLA(self.model, params)

    def initialize(self, assets):
        return prepare(self.config, assets.paths)

    def dataset(self, assets):
        return QVLAData(self.config, assets, self.model)

    def encoder(self, assets):
        return lambda batch: batch

    def batch(self, data, assets, step, part):
        t = self.config["training"]
        return data.batch(
            step, t["global_batch"], t["seed"], micro_batch_size=t["micro_batch"], micro_index=part
        )

    def objective(self, params, batch, rng):
        loss = self.bind(params).compute_loss(batch, rng)
        mask = batch["action_mask"][..., None] * batch.get(
            "action_dim_mask", jnp.ones_like(batch["actions"], dtype=bool)
        )
        count = (
            (mask.sum((1, 2)) > 0).sum() if self.model.loss_reduction == "equal_windows" else mask.sum()
        )
        return loss * count, count.astype(jnp.float32)

    def validation_sums(self, params, batch):
        from .timestep_sampling import sample_timesteps_jax

        def draw(raw):
            noise, time = jax.random.split(jax.random.wrap_key_data(raw))
            return (
                jax.random.normal(noise, batch["actions"].shape[1:]),
                sample_timesteps_jax(
                    time, (), self.model.training_timestep_sampling, flow_shift=self.model.flow_shift
                ),
            )

        noise, timestep = jax.vmap(draw)(batch["rng_data"])
        _, details = self.bind(params).compute_loss(
            batch, jax.random.key(0), noise=noise, timestep=timestep, return_details=True
        )
        valid = details["valid_count"]
        if (
            self.model.loss_reduction == "equal_windows"
            or self.config["training"]["validation"]["aggregation"] == "global_windows"
        ):
            total = (details["error_sum"] / jnp.maximum(valid, 1)).sum()
            count = (valid > 0).sum()
        else:
            total, count = details["error_sum"].sum(), valid.sum()
        return dict(loss=total, action_loss=total, count=count)
