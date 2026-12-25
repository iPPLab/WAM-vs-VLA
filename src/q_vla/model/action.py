import jax
import jax.numpy as jnp

from comparison import flow_match
from comparison.action import ActionBlock, embed_time

from .layers import Ops


def training_weight(timestep):
    return flow_match.training_weight(timestep.astype(jnp.float32) * 1000.0)


def flow_sigma(timestep):
    return timestep.astype(jnp.float32) * 1000.0 / 1000.0


def euler_step(x, velocity, delta):
    return x + velocity * delta.astype(x.dtype)


class ActionOps(Ops):
    def linear(self, x, p):
        if p.startswith(("action_expert.time_embedding.", "action_expert.time_projection.")):
            return Ops(self.weights, jnp.float32, self.mesh).linear(x, p)
        return super().linear(x, p)

    def norm(self, x, p=None, eps=1e-06, rms=False):
        z = x.astype(jnp.float32)
        if rms:
            mul = jax.lax.rsqrt(jnp.mean(z * z, -1, keepdims=True) + eps)
            if p is not None:
                mul = mul * self.p(p + ".weight").astype(jnp.float32)
            return (z * mul).astype(x.dtype)
        mean = jnp.mean(z, axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(z - mean), axis=-1, keepdims=True)
        z = (z - mean) * jax.lax.rsqrt(var + eps)
        if p is not None:
            fp = Ops(self.weights, jnp.float32, self.mesh)
            z = z * fp.p(p + ".weight") + fp.p(p + ".bias")
        return z.astype(x.dtype)

    def time_modulation(self, timestep, width):
        return embed_time(
            timestep,
            width,
            lambda x: self.linear(x, "action_expert.time_embedding.0"),
            lambda x: self.linear(x, "action_expert.time_embedding.2"),
            lambda x: self.linear(x, "action_expert.time_projection.1"),
        )[1]

    def bind_action(self, layer, config, angles) -> ActionBlock:
        p = f"action_expert.blocks.{layer}"
        fp = Ops(self.weights, jnp.float32, self.mesh)

        def norm(x):
            return self.norm(x, eps=config.eps)

        return ActionBlock(
            table=fp.p(p + ".modulation"),
            norm_attention=norm,
            project_qkv=lambda x: self.action_qkv(x, p + ".self_attn", config, angles),
            project_out=lambda x: self.linear(x.reshape(*x.shape[:2], -1), p + ".self_attn.o"),
            norm_ffn=norm,
            ffn_in=lambda x: self.linear(x, p + ".ffn.0"),
            ffn_out=lambda x: self.linear(x, p + ".ffn.2"),
        )
