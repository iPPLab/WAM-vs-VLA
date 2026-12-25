import jax
import jax.numpy as jnp

Y_MIN = 0.6065306597
WEIGHT_NORM_CONST = 0.1894955536
WEIGHT_EPS = 1e-10


class SchedulerError(ValueError):
    pass


def phi(u: jax.Array, shift: float) -> jax.Array:
    if shift <= 0:
        raise SchedulerError(f"shift must be positive, got {shift}")
    return shift * u / (1.0 + (shift - 1.0) * u)


def sample_training_t(
    rng: jax.Array, batch: int, shift: float, num_train_timesteps: int, copies: int = 1
) -> jax.Array:
    if batch <= 0:
        raise SchedulerError(f"batch must be positive, got {batch}")
    if copies < 1:
        raise SchedulerError(f"copies must be positive, got {copies}")
    shape = (batch,) if copies == 1 else (batch, copies)
    u = jax.random.uniform(rng, shape, dtype=jnp.float32)
    return phi(u, shift) * float(num_train_timesteps)


def _broadcast_right(sigma: jax.Array, rank: int) -> jax.Array:
    return sigma.reshape(*sigma.shape, *[1] * (rank - sigma.ndim))


def add_noise(x0: jax.Array, noise: jax.Array, t: jax.Array, num_train_timesteps: int) -> jax.Array:
    if x0.shape != noise.shape:
        raise SchedulerError(f"x0 {x0.shape} and noise {noise.shape} must match")
    if t.ndim not in (1, 2) or t.ndim > x0.ndim or t.shape != x0.shape[: t.ndim]:
        raise SchedulerError(
            f"t must be [B] or [B, S] agreeing with x0's leading dims {x0.shape}, got {t.shape}"
        )
    sigma = _broadcast_right((t / float(num_train_timesteps)).astype(x0.dtype), x0.ndim)
    return (1 - sigma) * x0 + sigma * noise


def training_target(x0: jax.Array, noise: jax.Array) -> jax.Array:
    if x0.shape != noise.shape:
        raise SchedulerError(f"x0 {x0.shape} and noise {noise.shape} must match")
    return noise - x0


def training_weight(t: jax.Array, num_train_timesteps: int = 1000) -> jax.Array:
    if num_train_timesteps != 1000:
        raise SchedulerError(
            f"Y_MIN / WEIGHT_NORM_CONST are hardcoded for num_train_timesteps=1000, got {num_train_timesteps}; recompute them before changing this"
        )
    steps = float(num_train_timesteps)
    y = jnp.exp(-2.0 * ((t.astype(jnp.float32) - steps / 2.0) / steps) ** 2)
    return (y - Y_MIN) / (WEIGHT_NORM_CONST + WEIGHT_EPS)


def build_inference_schedule(
    num_steps: int, shift: float, num_train_timesteps: int
) -> tuple[jax.Array, jax.Array]:
    if num_steps <= 0:
        raise SchedulerError(f"num_steps must be positive, got {num_steps}")
    u = jnp.linspace(1.0, 0.0, num_steps + 1, dtype=jnp.float32)
    sigma = phi(u, shift)
    return (sigma[:-1] * float(num_train_timesteps), sigma[1:] - sigma[:-1])


def step(velocity: jax.Array, delta: jax.Array, x: jax.Array) -> jax.Array:
    """x + velocity * delta. `delta` is a scalar (one schedule shared by the batch)."""
    if velocity.shape != x.shape:
        raise SchedulerError(f"velocity {velocity.shape} and x {x.shape} must match")
    return x + velocity * delta.astype(x.dtype)
