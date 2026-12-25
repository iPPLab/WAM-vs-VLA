"""Run the same policy as the simulator, without starting a robot or HTTP server."""

import json
import time

import numpy as np

from .config import read
from .serve import policy


def observation(path, config):
    if path is not None:
        with np.load(path, allow_pickle=False) as inputs:
            return inputs["canvas"], inputs["state"], inputs["instruction"].item()
    image = config["training"]["data"]["image_preprocessing"]
    arch = config["model"]["architecture"]
    dim = arch["proprio_dim"] if config["family"] == "w-wam" else arch["state_dim"]
    rng = np.random.default_rng(42)
    canvas = rng.integers(0, 256, (image["height"], image["width"], 3), dtype=np.uint8)
    return canvas, np.zeros(dim, np.float32), "pick up the object"


def predict(config, assets, args):
    protocol = read(args.protocol)
    if args.repeat < 1 or args.warmup < 0:
        raise ValueError("Use a positive repeat count and nonnegative warmup")
    timed = args.repeat > 1 or args.warmup > 0
    if timed and config["family"] == "w-wam" and protocol.get("text_cache", "disabled") != "disabled":
        raise ValueError("Set text_cache: disabled for timing")
    execute, meta = policy(config, assets, args.checkpoint, protocol)
    observations = [observation(p, config) for p in args.input or [None]]
    elapsed = []
    for count in (args.warmup, args.repeat):
        elapsed = []
        for i in range(count):
            obs = observations[i % len(observations)]
            start = time.perf_counter()
            actions = execute(*obs)
            elapsed.append((time.perf_counter() - start) * 1000)
            if not np.isfinite(actions).all():
                raise ValueError("Nonfinite predicted actions")
    if args.output:
        np.save(args.output, actions, allow_pickle=False)
    result = dict(
        family=config["family"],
        dataset=config["dataset"],
        step=meta["step"],
        input="npz" if args.input else "synthetic",
        shape=actions.shape,
        finite=True,
        action_rms=float(np.sqrt(np.mean(np.square(actions)))),
    )
    if timed:
        result.update(
            warmup=args.warmup,
            calls=args.repeat,
            mean_ms=float(np.mean(elapsed)),
            p50_ms=float(np.median(elapsed)),
            p95_ms=float(np.percentile(elapsed, 95)),
        )
    print(json.dumps(result))
