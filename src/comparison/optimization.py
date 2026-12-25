"""Global-batch reduction and optimizer shared by both objectives."""

import jax
import jax.numpy as jnp
import optax


def optimizer(t):
    warmup = max(1, int(t["steps"] * t["warmup_ratio"]))
    schedule = optax.warmup_cosine_decay_schedule(
        t["peak_lr"] / warmup, t["peak_lr"], warmup, t["steps"], end_value=t["end_lr"]
    )
    tx = optax.chain(
        optax.clip_by_global_norm(t["clip"]),
        optax.adamw(
            schedule, b1=t["beta1"], b2=t["beta2"], eps=t["eps"], weight_decay=t["weight_decay"]
        ),
    )
    return tx, schedule


def gradients(objective, params, batch, rng):
    # A partially padded microbatch contributes its valid-window count.
    (total, count), grad = jax.value_and_grad(objective, has_aux=True)(params, batch, rng)
    return grad, total, count


def update(tx, params, state, grad, count):
    grad = jax.tree.map(lambda g: g / jnp.maximum(count, 1), grad)
    updates, state = tx.update(grad, state, params)
    return optax.apply_updates(params, updates), state, optax.global_norm(grad)
