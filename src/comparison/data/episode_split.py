import hashlib

import numpy as np


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def split_episodes(episodes, validation_fraction, seed, *, stratify_by=None):
    if not 0 < validation_fraction < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Invalid episode split fraction or seed")
    if stratify_by is None:
        order = np.random.default_rng(stable_seed(seed, "split")).permutation(len(episodes))
        cut = int(len(episodes) * (1 - validation_fraction))
        if not 0 < cut < len(episodes):
            raise ValueError("Empty train or validation episode split")
        return np.sort(order[:cut]), np.sort(order[cut:])
    if stratify_by != ["task_key"]:
        raise ValueError("Expected task_key stratification or an unstratified split")
    groups = {}
    for i, episode in enumerate(episodes):
        task = episode.get("task_key")
        if not isinstance(task, str) or not task:
            raise ValueError("task stratification requires task_key")
        groups.setdefault(task, []).append(i)
    train, validation = ([], [])
    for task, indices in sorted(groups.items()):
        indices.sort(key=lambda i: episodes[i]["episode_id"])
        order = np.random.default_rng(stable_seed(seed, "task-split-v1", task)).permutation(indices)
        cut = int(len(indices) * (1 - validation_fraction))
        if not 0 < cut < len(indices):
            raise ValueError("each task needs nonempty train and validation trajectories")
        train.extend(order[:cut])
        validation.extend(order[cut:])
    if not groups:
        raise ValueError("empty episode inventory")
    return (np.sort(train), np.sort(validation))


def validate_train_statistics(stats, options, split_manifest):
    """Reject hold-out leakage or statistics for another dataset/split."""
    p = stats.get("provenance", {})
    if (
        split_manifest is None
        or p.get("normalization_scope") != "train_only"
        or p.get("manifest_sha256") != options["manifest_sha256"]
        or (p.get("episode_split") != options.get("episode_split"))
        or (p.get("train_episode_ids") != split_manifest["train_episode_ids"])
        or (p.get("validation_episode_ids") != split_manifest["validation_episode_ids"])
        or (stats.get("num_episodes") != len(split_manifest["train_episode_ids"]))
        or (stats.get("num_transition") != split_manifest["train_windows"])
    ):
        raise ValueError("normalization statistics do not match the held-out episode split")
