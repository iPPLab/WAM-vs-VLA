import jax
import jax.numpy as jnp
from flax import nnx

from q_vla.timestep_sampling import sample_timesteps_jax

from .action import ActionOps, euler_step, flow_sigma, training_weight
from .layers import Ops, text_angles


class QVLA(nnx.Module):
    """Dotted parameter names retain the HF [out, in] checkpoint layout."""

    def __init__(self, config, weights, mesh=None):
        self.config = config
        self.mesh = mesh
        self.params = nnx.Dict({name: nnx.Param(x) for name, x in weights.items()})

    @property
    def weights(self):
        return {k: v[...] for k, v in self.params.items()}

    def ops(self):
        return Ops(
            self.weights,
            getattr(jnp, self.config.compute_dtype),
            self.mesh,
            self.config.remat("vision"),
        )

    def encode_prefix(self, batch):
        op, c = (self.ops(), self.config)
        x = op.p("language_model.embed_tokens.weight")[batch["input_ids"]]
        deep = ()
        if "patches" in batch:
            visual, deep = op.vision(batch, c.vision)
            index = batch["image_indices"]
            gather = jnp.maximum(index, 0)[..., None]
            x = jnp.where((index >= 0)[..., None], jnp.take_along_axis(visual, gather, 1), x)
            deep = tuple(
                jnp.where((index >= 0)[..., None], jnp.take_along_axis(d, gather, 1), 0) for d in deep
            )
        x = jnp.concatenate((x, op.linear(batch["state"], "state_proj")[:, None]), 1)
        mask = jnp.concatenate((batch["prefix_mask"], jnp.ones_like(batch["prefix_mask"][:, :1])), 1)
        pos = batch["position_ids"]
        maximum = jnp.where(batch["prefix_mask"][..., None], pos, -1).max((1, 2)) + 1
        pos = jnp.concatenate((pos, jnp.broadcast_to(maximum[:, None, None], (x.shape[0], 1, 3))), 1)
        angles = text_angles(pos, c.text)
        attn_mask = mask[:, :, None] & mask[:, None]
        if c.prefix_attention == "causal":
            attn_mask &= jnp.tril(jnp.ones((x.shape[1], x.shape[1]), dtype=bool))
        kv = []
        for i in range(c.text.num_hidden_layers):

            def block(z, layer=i):
                return op.text_block(z, angles, attn_mask, f"language_model.layers.{layer}", c.text)

            x, k, v = (jax.checkpoint(block) if c.remat("text") else block)(x)
            if c.mot_start_layer <= i < c.mot_start_layer + c.action.num_layers:
                kv.append((k, v))
            if i < len(deep):
                x += jnp.concatenate((deep[i], jnp.zeros_like(x[:, :1])), 1)
        return (tuple(kv), mask, maximum + 1)

    def denoise(self, cache, actions, timestep, action_mask=None):
        c = self.config

        op = ActionOps(self.weights, getattr(jnp, c.compute_dtype), self.mesh)
        if (
            actions.ndim != 3
            or actions.shape[-1] != c.action_dim
            or timestep.shape != actions.shape[:1]
        ):
            raise ValueError("Expected actions [B,H,A] and timestep [B]")
        kv, pmask, origin = cache
        positions = origin[:, None] + jnp.arange(actions.shape[1])[None]
        action_angles = text_angles(
            jnp.broadcast_to(positions[..., None], (*positions.shape, 3)), c.text
        )
        if action_mask is None:
            action_mask = jnp.ones(actions.shape[:2], dtype=bool)
        attention_mask = jnp.ones_like(action_mask) if c.action_padding_attention else action_mask
        mod = op.time_modulation(timestep.astype(jnp.float32) * c.timestep_scale, c.action.freq_dim)
        mask = attention_mask[:, :, None] & jnp.concatenate((pmask, attention_mask), 1)[:, None]
        x = op.linear(actions, "action_expert.action_encoder")
        for i, (k, v) in enumerate(kv):

            def block(z, pk, pv, layer=i):
                expert = op.bind_action(layer, c.action, action_angles)
                repeat = c.action.num_heads // pk.shape[2]
                actions, _ = expert(z, mod, jnp.repeat(pk, repeat, 2), jnp.repeat(pv, repeat, 2), mask)
                return actions

            x = (jax.checkpoint(block) if c.remat("action") else block)(x, k, v)
        return op.linear(x, "action_expert.head") * attention_mask[..., None]

    def __call__(self, batch, noisy_actions, timestep):
        return self.denoise(
            self.encode_prefix(batch), noisy_actions, timestep, batch.get("action_mask")
        )

    def compute_loss(self, batch, rng, noise=None, timestep=None, *, return_details=False):
        actions = batch["actions"]
        nkey, tkey = jax.random.split(rng)
        if noise is None:
            noise = jax.random.normal(nkey, actions.shape)
        if timestep is None:
            timestep = sample_timesteps_jax(
                tkey,
                actions.shape[:1],
                self.config.training_timestep_sampling,
                flow_shift=self.config.flow_shift,
            )

        actions, noise = (actions.astype(jnp.float32), noise.astype(jnp.float32))
        sigma = flow_sigma(timestep)
        noisy = (1 - sigma[:, None, None]) * actions + sigma[:, None, None] * noise
        pred = self(batch, noisy, timestep)
        mask = batch.get("action_mask", jnp.ones(actions.shape[:2], dtype=bool))[..., None]
        weights = mask * batch.get("action_dim_mask", jnp.ones_like(actions, dtype=bool))
        errors = jnp.square(pred.astype(jnp.float32) - (noise - actions).astype(jnp.float32)) * weights
        if self.config.timestep_loss_weighting == "flow_match":
            weight = training_weight(timestep)
            errors = errors * weight[:, None, None]
        loss = errors.sum() / jnp.maximum(weights.sum(), 1)
        if self.config.loss_reduction == "equal_windows":
            counts = weights.sum(axis=(1, 2))
            valid = counts > 0
            means = errors.sum(axis=(1, 2)) / jnp.maximum(counts, 1)
            loss = jnp.where(valid, means, 0).sum() / jnp.maximum(valid.sum(), 1)
        if return_details:
            return (
                loss,
                {
                    "error_sum": errors.sum(axis=(1, 2)),
                    "valid_count": weights.sum(axis=(1, 2)),
                    "timestep": timestep,
                },
            )
        return loss

    def sample_actions(self, batch, rng, noise=None, num_steps=10):
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        if noise is None:
            noise = jax.random.normal(
                rng, (batch["state"].shape[0], self.config.action_horizon, self.config.action_dim)
            )
        cache = self.encode_prefix(batch)
        u = jnp.linspace(1, 0, num_steps + 1)
        s = self.config.flow_shift
        times = s * u / (1 + (s - 1) * u)
        noise = noise.astype(getattr(jnp, self.config.compute_dtype))

        def step(i, x):
            t = jnp.broadcast_to(times[i], (x.shape[0],))

            velocity = self.denoise(cache, x, t, batch.get("action_mask"))
            return euler_step(x, velocity, times[i + 1] - times[i])

        x = jax.lax.fori_loop(0, num_steps, step, noise)
        return x * batch.get("action_mask", jnp.ones(x.shape[:2], dtype=bool))[..., None]
