"""A shared split, permutation and action window for both policy families."""

import hashlib
import json

import numpy as np

from .episode_split import split_episodes, validate_train_statistics
from .epoch_sampling import EpochWindowSampler
from .normalization import FieldNormalizer
from .twp3 import TwpDataset
from .twp4 import Twp4Dataset


def sample_keys(seed, records, *, step=None):
    identities = [[seed, r["episode_id"], r["start"]] for r in records]
    if step is not None:
        identities = [[*identity, step] for identity in identities]
    return np.stack(
        [
            np.frombuffer(
                hashlib.sha256(json.dumps(i, separators=(",", ":")).encode()).digest()[:8], dtype="<u4"
            )
            for i in identities
        ]
    )


class Windows:
    def __init__(self, config, runtime, state_dim, action_dim):
        self.config, self.runtime = config, runtime
        t = config["training"]
        o = self.options = t["data"]
        self.horizon = t["horizon"]
        self.state_dim, self.action_dim = state_dim, action_dim
        self.seed = t["seed"]
        self.twp4 = o["format"] == "rpl_twp4"
        if not self.twp4 and o["format"] != "robotwin_twp3":
            raise ValueError("Unknown dataset format")
        if o["action_shift"] != (0 if self.twp4 else 1):
            raise ValueError("Action shift differs from the row format")
        if o["sampling"] != "full_window_shuffle":
            raise ValueError("Expected full-window epoch sampling")
        if self.twp4:
            full = Twp4Dataset(
                runtime,
                options=o,
                cache_bytes=o["cache_mib"] * 2**20,
                indexed=t["input_pipeline"]["indexed_reads"],
            )
            if (full.spec["action_dim"], full.spec["state_dim"]) != (self.action_dim, self.state_dim):
                raise ValueError("dataset action/state dimensions differ from model")
        else:
            if o.get("manifest_sha256"):
                with runtime.open_asset("training_data", "MANIFEST.json") as stream:
                    if hashlib.sha256(stream.read()).hexdigest() != o["manifest_sha256"]:
                        raise ValueError("RoboTwin manifest checksum mismatch")
            full = TwpDataset(
                runtime,
                tasks=o.get("tasks"),
                cache_bytes=o["cache_mib"] * 2**20,
                indexed=t["input_pipeline"]["indexed_reads"],
            )
        self.tasks = sorted({e["task_key"] for e in full.episodes})
        if o.get("expected_task_count") is not None and len(self.tasks) != o["expected_task_count"]:
            raise ValueError("dataset task count mismatch")
        split = o["episode_split"]
        if split["validation_fraction"] == 0:
            train, val = (np.arange(len(full.episodes)), [])
        else:
            train, val = split_episodes(
                full.episodes,
                split["validation_fraction"],
                split["seed"],
                stratify_by=split.get("stratify_by"),
            )
        self.dataset = full.select(train, split="train")
        self.validation_dataset = full.select(val, split="validation") if len(val) else None
        self.split_manifest = dict(
            train_episode_ids=[e["episode_id"] for e in self.dataset.episodes],
            validation_episode_ids=[full.episodes[i]["episode_id"] for i in val],
            options=split,
            train_windows=self.dataset.total,
            validation_windows=self.validation_dataset.total
            if self.validation_dataset is not None
            else 0,
            source_fingerprint=full.fingerprint.hex(),
        )
        roles = o["camera_roles"]
        if not roles or len(set(roles)) != len(roles):
            raise ValueError("camera roles must be nonempty and unique")
        self.cameras = [full.camera_roles.index(r) for r in roles]
        self.inventory = full.episodes
        expected_hashes = None
        if o.get("epoch_order_asset"):
            with runtime.open_asset(o["epoch_order_asset"]) as f:
                order_blob = f.read()
            if hashlib.sha256(order_blob).hexdigest() != o["epoch_order_sha256"]:
                raise ValueError("epoch-order manifest SHA256 mismatch")
            order_contract = json.loads(order_blob)
            if (
                order_contract["seed"],
                order_contract["total"],
                order_contract["global_batch"],
                order_contract["tail"],
            ) != (
                self.seed,
                self.dataset.total,
                t["global_batch_size"],
                o.get("epoch_tail", "masked_no_io"),
            ):
                raise ValueError("epoch-order contract differs from selected data")
            expected_hashes = order_contract["epoch_hashes"]
        self.epoch_sampler = EpochWindowSampler(
            self.dataset.total,
            t["global_batch_size"],
            self.seed,
            tail=o.get("epoch_tail", "masked_no_io"),
            expected_hashes=expected_hashes,
        )
        with runtime.open_asset("normalization") as f:
            stats_blob = f.read()
        if hashlib.sha256(stats_blob).hexdigest() != o["stats_sha256"]:
            raise ValueError("normalization SHA256 mismatch")
        stats = json.loads(stats_blob)
        if o.get("require_train_only_statistics", False):
            validate_train_statistics(stats, o, self.split_manifest)
        self.norms = {}
        for name, dim in (("state", self.state_dim), ("action", self.action_dim)):
            mode = o.get("normalization_mode", "z-score")
            if mode == "z-score" and np.any(np.asarray(stats[name]["default"]["global_std"]) <= 0):
                raise ValueError("invalid normalization standard deviation")
            self.norms[name] = FieldNormalizer(stats[name]["default"], mode, dim)
        self.zero_dims = o.get("padding_action_zero_dims", [])
        if len(set(self.zero_dims)) != len(self.zero_dims) or any(
            type(i) is not int or not 0 <= i < self.action_dim for i in self.zero_dims
        ):
            raise ValueError("invalid padding_action_zero_dims")

    def normalized(self, name, value):
        return self.norms[name].forward(value)

    def records(self, positions, dataset):
        result = []
        for position in positions:
            if position < 0:
                result.append(dict(episode_id=-1, start=-1))
                continue
            index = int(np.searchsorted(dataset.ends, position, side="right"))
            start = int(position - (dataset.ends[index - 1] if index else 0))
            result.append(dict(episode_id=dataset.episodes[index]["episode_id"], start=start))
        return result

    def target(self, episode, start):
        state = episode.states if self.twp4 else episode.qpos
        actions = episode.actions if self.twp4 else episode.qpos
        n = len(state)
        if state.shape != (n, self.state_dim) or actions.shape != (n, self.action_dim):
            raise ValueError("Episode dimensions differ from the model")
        indices = start + self.options["action_shift"] + np.arange(self.horizon)
        selected = actions[np.minimum(indices, n - 1)].copy()
        selected[np.ix_(indices >= n, self.zero_dims)] = 0
        return self.normalized("state", state[start]), self.normalized("action", selected), indices < n
