import re


def tensor_axis(name):
    if name == "language_model.embed_tokens.weight":
        return 1
    stem = name.rsplit(".", 1)[0]
    column = bool(
        re.search(
            "language_model\\.layers\\.\\d+\\.(self_attn\\.[qkv]_proj|mlp\\.(gate_proj|up_proj))$|action_expert\\.blocks\\.\\d+\\.((self_attn|cross_attn)\\.[qkv]|ffn\\.0)$",
            stem,
        )
    )
    row = bool(
        re.search(
            "language_model\\.layers\\.\\d+\\.(self_attn\\.o_proj|mlp\\.down_proj)$|action_expert\\.blocks\\.\\d+\\.((self_attn|cross_attn)\\.o|ffn\\.2)$",
            stem,
        )
    )
    if column:
        return 0
    if row and name.endswith(".weight"):
        return 1
    if re.search("action_expert\\.blocks\\.\\d+\\.(self_attn|cross_attn)\\.norm_[qk]\\.weight$", name):
        return 0
    return None


def constrain(x, mesh, axes):
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    return jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P(*axes)))


def activation(x, mesh, *, tensor=False):
    if mesh is None or mesh.shape.get("tensor", 1) == 1:
        return x
    return constrain(x, mesh, [("data", "fsdp"), *[None] * (x.ndim - 2), "tensor" if tensor else None])
