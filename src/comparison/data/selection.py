"""Nested episode pools independent of index order, with one rank per episode."""

import hashlib
import json
from collections import defaultdict


def read_index(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Expected a nonempty index with unique episode IDs in {path}")
    for row in rows:
        row["npz"] = path.parent / row["npz"]
    return rows


def _ranked(rows, quota, identity):
    if len(rows) < quota:
        raise ValueError(f"Only {len(rows)} candidates for {identity[2:]}, need {quota}")

    def rank(row):
        encoded = json.dumps([*identity, row["id"]], separators=(",", ":")).encode()
        return hashlib.sha256(encoded).digest(), row["id"]

    return sorted(rows, key=rank)[:quota]


def mix_episodes(base, extra, options):
    """Preserve the source order conventions used to build the paper's training windows."""
    seed, quota = options["seed"], options["quota"]
    if type(seed) is not int or type(quota) is not int or quota <= 0:
        raise ValueError("Mixing requires an integer seed and positive integer quota")
    if {r["id"] for r in base}.intersection(r["id"] for r in extra):
        raise ValueError("Use distinct episode IDs across both indices")
    tasks = sorted({r["task"] for r in base})
    groups = defaultdict(list)
    chosen = []
    if options["source"] == "libero_plus":
        categories = options["categories"]
        if not categories or len(set(categories)) != len(categories):
            raise ValueError("Specify distinct LIBERO-Plus categories")
        for row in extra:
            groups[row["task"], row["category"]].append(row)
        for task in tasks:
            for category in sorted(categories):
                key = [seed, "libero-plus-task-category-v1", task, category]
                chosen.extend(_ranked(groups[task, category], quota, key))
        base = sorted(base, key=lambda r: (r["suite"], r["episode_index"], r["id"]))
    elif options["source"] == "mimicgen":
        for row in extra:
            groups[row["task"]].append(row)
        for task in tasks:
            chosen.extend(_ranked(groups[task], quota, [seed, "mg-subset-v1", task]))

        def index(row):
            return row["episode_index"], row["id"]

        base = sorted(base, key=index)
        chosen.sort(key=index)
    else:
        raise ValueError("mix.source must be libero_plus or mimicgen")
    return base + chosen
