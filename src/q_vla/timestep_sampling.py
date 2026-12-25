import math
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class TimestepSamplingConfig:
    distribution: str = "flow_shift"
    alpha: float = 1.5
    beta: float = 1.0
    min_time: float = 0.001
    max_time: float = 1.0

    def __post_init__(self):
        if self.distribution not in ("uniform", "beta", "flow_shift"):
            raise ValueError("timestep_sampling.distribution must be uniform, beta, or flow_shift")
        for name in ("alpha", "beta", "min_time", "max_time"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"timestep_sampling.{name} must be finite")
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("timestep_sampling alpha and beta must be positive")
        if not 0 <= self.min_time < self.max_time <= 1:
            raise ValueError("timestep_sampling requires 0 <= min_time < max_time <= 1")

    @classmethod
    def from_mapping(cls, value):
        if not isinstance(value, dict):
            raise ValueError("timestep_sampling must be a mapping")
        allowed = {"distribution", "alpha", "beta", "min_time", "max_time"}
        if "distribution" not in value or set(value) - allowed:
            raise ValueError("timestep_sampling requires distribution and only known fields")
        return cls(**value)


def uniform_timesteps_jax(key, shape):
    import jax

    return jax.random.uniform(key, shape)


@lru_cache(maxsize=32)
def beta_timesteps_jax(key, shape, options):
    import jax

    return (
        jax.random.beta(key, options.alpha, options.beta, shape) * (options.max_time - options.min_time)
        + options.min_time
    )


def sample_timesteps_jax(key, shape, options, *, flow_shift=1.0):
    if options.distribution == "beta":
        return beta_timesteps_jax(key, shape, options)
    u = uniform_timesteps_jax(key, shape)
    if options.distribution == "uniform":
        return u
    return flow_shift * u / (1 + (flow_shift - 1) * u)
