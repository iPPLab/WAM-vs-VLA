import jax
from jax.sharding import PartitionSpec as P


def shard_activation(x):
    if jax.sharding.get_abstract_mesh().empty or x.shape[0] == 1:
        return x
    return jax.lax.with_sharding_constraint(x, P(("data", "fsdp")))
