"""Run the simulator in its own Python environment."""

import argparse
import fcntl
import hashlib
import io
import json
import sys
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class Client:
    def __init__(self, path, port):
        self.url = f"http://127.0.0.1:{port}/"
        self.protocol = hashlib.sha256(path.read_bytes()).hexdigest()
        with urllib.request.urlopen(self.url, timeout=10) as r:
            self.metadata = json.load(r)
        if self.metadata["protocol"] != self.protocol:
            raise ValueError("Server is running a different protocol")

    def __call__(self, canvas, state, instruction):
        buf = io.BytesIO()
        np.savez(buf, canvas=canvas, state=np.asarray(state, np.float32), instruction=str(instruction))
        req = urllib.request.Request(self.url, data=buf.getvalue(), headers={"Protocol": self.protocol})
        with urllib.request.urlopen(req, timeout=900) as r:
            actions = np.asarray(json.load(r), np.float32)
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite prediction")
        return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="Continue a RoboTwin result and seed journal"
    )
    parser.add_argument("--limit", type=int, help="Stop after N completed trials for a rollout check")
    for k in ("root", "helper"):
        parser.add_argument("--" + k, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    cfg = yaml.safe_load(args.protocol.read_bytes())
    name = cfg["benchmark"]
    if args.resume and not name.startswith("robotwin"):
        parser.error("--resume is available only for RoboTwin")
    args.output = args.output.resolve()
    search = None
    client = Client(args.protocol, args.port)
    if name.startswith("libero"):
        from libero_suite import evaluate

        rows = evaluate(cfg, client)
    elif name == "robocasa":
        from kitchen import evaluate

        if not all([args.root, args.helper]):
            parser.error("Supply --root --helper")
        rows = evaluate(cfg, client, args.root, args.helper)
    elif name.startswith("robotwin"):
        from twin import evaluate
        from twin_seeds import SeedSearch

        if not args.root:
            parser.error("Supply --root")
        search = SeedSearch(cfg)
        rows = evaluate(cfg, client, args.root, search)
    else:
        parser.error("Franka has no simulation driver")
    target = cfg["expected_trials"] if args.limit is None else args.limit
    if not 1 <= target <= cfg["expected_trials"]:
        parser.error("Invalid limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        mode = "r+" if args.resume else "x"
        out = files.enter_context(args.output.open(mode))
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = [json.loads(line) for line in out] if args.resume else []
        if len(previous) > target:
            parser.error("--limit must be at least the number of completed trials")
        if search:
            path = args.output.with_name(args.output.name + ".seeds.jsonl")
            journal = files.enter_context(path.open(mode))
            search.attach(journal, client.metadata, previous, args.resume)
        successes = done = 0
        groups = {}

        def count(row):
            nonlocal successes, done
            done += 1
            successes += row["success"]
            group = groups.setdefault(row["group"], [0, 0])
            group[0] += row["success"]
            group[1] += 1

        for row in previous:
            count(row)
        if done < target:
            for row in rows:
                out.write(json.dumps({**client.metadata, **row}) + "\n")
                out.flush()
                count(row)
                print(f"{done}/{target}   {successes}/{done}  {successes / done:.2%}", flush=True)
                if args.limit and done == target:
                    break
    if done != target:
        raise RuntimeError(f"Incomplete panel: {done} of {target}")
    for label, (n, m) in groups.items():
        print(f"{label}: {n}/{m} ({n / m:.2%})")


if __name__ == "__main__":
    main()
