"""Functional JAX update over the backend's native parameter tree."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from .bundle import save_metadata
from .optimization import gradients, optimizer, update
from .validation import validator


def backend(config):
    if config["family"] == "w-wam":
        from w_wam.backend import Backend
    else:
        from q_vla.backend import Backend
    return Backend(config)


def mesh():
    return Mesh(
        np.array(jax.devices()).reshape(1, -1),
        ("data", "fsdp"),
        axis_types=(jax.sharding.AxisType.Auto,) * 2,
    )


def layout(tree, devices):
    def shard(path, x):
        axes = [None] * x.ndim
        n = devices.size
        candidates = [i for i, d in enumerate(x.shape) if d % n == 0]
        if n > 1 and candidates and x.size >= 262144:
            axis = max(candidates, key=lambda i: x.shape[i])
            if "visual.blocks." in str(path) and "linear_fc1.weight" in str(path) and 1 in candidates:
                axis = 1
            axes[axis] = "fsdp"
        return NamedSharding(devices, P(*axes))

    return jax.tree_util.tree_map_with_path(shard, tree)


def restore(path, shapes, devices, dtype=jnp.bfloat16):
    target = jax.tree.map(
        lambda x, s: jax.ShapeDtypeStruct(x.shape, dtype, sharding=s), shapes, layout(shapes, devices)
    )
    with ocp.StandardCheckpointer() as ck:
        return ck.restore(Path(path).resolve(), target)


def train(config, assets, directory, *, recipe, dataset, stop_after=None):
    t = config["training"]
    batch_size = t["micro_batch"]
    parts = t["global_batch"] // batch_size
    devices = mesh()
    if batch_size % devices.size:
        raise ValueError("micro_batch must be divisible by the global device count")
    net = backend(config)
    data = net.dataset(assets)
    out = Path(directory).resolve()
    try:
        if config["expected_windows"] and data.dataset.total != config["expected_windows"]:
            raise ValueError(f"Unexpected training window count {data.dataset.total}")
        if t["epochs"] and data.epoch_sampler.steps_per_epoch * t["epochs"] != t["steps"]:
            raise ValueError("Training window count does not match schedule")
        if jax.process_index() == 0:
            out.mkdir(parents=True, exist_ok=False)
            (out / "experiment.json").write_text(json.dumps(config, indent=2))
            (out / "split.json").write_text(json.dumps(data.split_manifest, default=int))
        with jax.set_mesh(devices), ocp.StandardCheckpointer() as ck:
            placement = layout(net.shapes, devices)
            raw = net.initialize(assets)
            params = jax.tree.map(
                lambda a, s: jax.make_array_from_callback(a.shape, s, lambda idx: a[idx]),
                raw,
                placement,
            )
            del raw
            encode = net.encoder(assets)
            tx, schedule = optimizer(t)
            state_specs = layout(jax.eval_shape(tx.init, params), devices)
            state = jax.jit(tx.init, out_shardings=state_specs)(params)

            def accumulate(p, g, b, key):
                delta, total, count = gradients(net.objective, p, b, key)
                return jax.tree.map(jnp.add, g, delta), total, count

            scalar = NamedSharding(devices, P())
            acc = jax.jit(accumulate, out_shardings=(placement, scalar, scalar), donate_argnums=(1,))
            apply = jax.jit(
                lambda p, s, g, n: update(tx, p, s, g, n),
                out_shardings=(placement, state_specs, scalar),
                donate_argnums=(0, 1),
            )
            zero = jax.jit(lambda tree: jax.tree.map(jnp.zeros_like, tree), out_shardings=placement)
            export = jax.jit(
                lambda tree: jax.tree.map(lambda x: x.astype(jnp.bfloat16), tree),
                out_shardings=placement,
            )
            batch_layout = NamedSharding(devices, P(("data", "fsdp")))
            validate = validator(net, data, assets, encode, batch_layout, out)
            if validate and t["validation"]["on_start"]:
                validate(params, 0)
            for step in range(stop_after or t["steps"]):
                summed = zero(params)
                total = count = 0.0
                key = jax.device_put(jax.random.fold_in(jax.random.key(t["seed"]), step), scalar)
                for part in range(parts):
                    local = net.batch(data, assets, step, part)
                    batch = jax.tree.map(
                        lambda x: jax.make_array_from_process_local_data(batch_layout, x), local
                    )
                    summed, value, n = acc(
                        params,
                        summed,
                        encode(batch),
                        jax.random.fold_in(key, part) if parts > 1 else key,
                    )
                    total += value
                    count += n
                if step == 0:
                    jax.block_until_ready((summed, total, count))
                params, state, norm = apply(params, state, summed, count)
                loss = float(total / count)
                if not np.isfinite([loss, float(norm)]).all():
                    raise FloatingPointError(f"Nonfinite update {step + 1}")
                done = step + 1
                # All hosts must dispatch the same JAX operations, including scalar metrics.
                lr = float(schedule(step))
                if jax.process_index() == 0:
                    print(
                        json.dumps(dict(step=done, loss=loss, grad_norm=float(norm), lr=lr)),
                        flush=True,
                    )
                if validate and done % t["validation"]["every"] == 0:
                    validate(params, done)
                if (
                    done == t["steps"]
                    or done % t["save_every"] == 0
                    or (t["save_epochs"] and done % data.epoch_sampler.steps_per_epoch == 0)
                ):
                    folder = out / "bf16" / str(done)
                    folder.mkdir(parents=True, exist_ok=True)
                    ck.save(folder / "params", export(params))
                    ck.wait_until_finished()
                    if jax.process_index() == 0:
                        save_metadata(
                            folder,
                            config,
                            done,
                            recipe,
                            dataset,
                            assets.paths["normalization"],
                            text_source=getattr(data, "text_source", None),
                        )
    finally:
        data.close()
