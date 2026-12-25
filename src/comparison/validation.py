"""Held-out trajectory losses, independent of closed-loop simulation."""

import json
from collections import defaultdict

import jax
import numpy as np

from .data.episode_split import stable_seed


def _sample_task(capacities, count, rng):
    """Share the quota across trajectories, then sample one window per time interval."""
    if sum(capacities) < count:
        raise ValueError(f"Need {count} held-out windows per task, found {sum(capacities)}")
    order = rng.permutation(len(capacities))
    quotas = np.zeros(len(capacities), dtype=int)
    for _ in range(count):
        for i in order:
            if quotas[i] < capacities[i]:
                quotas[i] += 1
                order = np.roll(order, -1)
                break
    chosen = []
    for i, quota in enumerate(quotas):
        if quota:
            edges = np.arange(quota + 1) * capacities[i] // quota
            chosen.extend((i, int(rng.integers(a, b))) for a, b in zip(edges[:-1], edges[1:]))
    rng.shuffle(chosen)
    return chosen


def panel(data, options):
    ds = data.validation_dataset
    if ds is None:
        raise ValueError("Validation needs a nonempty held-out split")
    groups = defaultdict(list)
    for i, ep in enumerate(ds.episodes):
        groups[ep["task_key"]].append(i)
    if set(groups) != set(data.tasks):
        raise ValueError("Every task must have a held-out episode for validation")
    offsets = np.r_[0, ds.ends]
    result = {}
    for task, indices in sorted(groups.items()):
        sizes = [int(offsets[i + 1] - offsets[i]) for i in indices]
        if options["full_dataset"]:
            chosen = ((i, j) for i, size in enumerate(sizes) for j in range(size))
        else:
            rng = np.random.default_rng(stable_seed(options["seed"], "eval-panel-v2", task))
            chosen = _sample_task(sizes, options["samples_per_task"], rng)
        result[task] = [int(offsets[indices[i]] + start) for i, start in chosen]
    return result


def validator(net, data, assets, encode, batch_layout, out):
    options = net.config["training"]["validation"]
    if not options["enabled"]:
        return None
    size = options["batch_size"]
    if size % jax.device_count():
        raise ValueError("Validation batch size must be divisible by the number of devices")
    tasks = panel(data, options)
    if jax.process_index() == 0:
        (out / "validation.json").write_text(json.dumps(tasks))
    local_slots = assets.batch_positions(size)
    compute = jax.jit(net.validation_sums)

    def evaluate(params, step):
        per_task = []
        for positions in tasks.values():
            totals = defaultdict(float)
            for start in range(0, len(positions), size):
                part = positions[start : start + size]
                slots = np.full(size, -1, np.int64)
                slots[: len(part)] = part
                local = data.validation_batch(slots[local_slots], options["rng_seed"])
                batch = jax.tree.map(
                    lambda x: jax.make_array_from_process_local_data(batch_layout, x), local
                )
                for key, value in compute(params, encode(batch)).items():
                    totals[key] += float(value)
            per_task.append(totals)
        counts = np.array([task["count"] for task in per_task])
        if not np.all(counts > 0):
            raise ValueError("Validation task has no valid targets")
        weights = counts if options["aggregation"] == "global_windows" else None
        metrics = {}
        for key in per_task[0].keys() - {"count"}:
            mean = np.array([task[key] for task in per_task]) / counts
            metrics["validation/" + key] = float(np.average(mean, weights=weights))
        if not np.isfinite(list(metrics.values())).all():
            raise FloatingPointError(f"Nonfinite validation loss at step {step}")
        if jax.process_index() == 0:
            print(
                json.dumps(
                    dict(step=step, validation_windows=sum(map(len, tasks.values())), **metrics)
                ),
                flush=True,
            )
        return metrics

    return evaluate
