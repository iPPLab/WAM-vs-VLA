import copy
import hashlib
import io
import json
import struct
import threading
from collections import OrderedDict
from pathlib import PurePosixPath

import numpy as np
from PIL import Image

from comparison.data.twp3 import EpisodeFile, TwpDataset


class IndexedEpisode:
    def __init__(self, file, item, spec, max_bytes):
        self.file = file
        header = file.read(0, 164)
        if len(header) != 164:
            raise ValueError("truncated TWP4 header")
        magic, version, count, index, n, nc, da, ds, tr, tl, td = struct.unpack_from("<4s10I", header)
        if (magic, version, count, tr, tl, td) != (b"TWP4", 4, 6, 0, 0, 0):
            raise ValueError("unsupported TWP4 header")
        if (index, n, nc, da, ds) != (
            item["episode_index"],
            item["frames"],
            len(item["cameras"]),
            spec["action_dim"],
            spec["state_dim"],
        ) or min(n, nc, da, ds) < 1:
            raise ValueError("TWP4 manifest geometry mismatch")
        sections, cursor = ({}, 164)
        for i, expected in enumerate((8, 7, 2, 9, 1, 4)):
            tag, offset, size = struct.unpack_from("<IQQ", header, 44 + i * 20)
            if tag != expected or offset != cursor or size < 1:
                raise ValueError("invalid TWP4 section table")
            sections[tag] = (offset, size)
            cursor += size
        if cursor != item["bytes"]:
            raise ValueError("TWP4 file size mismatch")
        self.jpeg_start, self.jpeg_size = sections[4]
        if self.jpeg_start > max_bytes:
            raise ValueError("TWP4 metadata exceeds cache budget")
        for tag, size in ((7, n * ds * 4), (2, n * da * 4), (9, n * 8), (1, n * nc * 4)):
            if sections[tag][1] != size:
                raise ValueError("TWP4 numeric section shape mismatch")
        body = file.read(164, self.jpeg_start)
        if len(body) != self.jpeg_start - 164:
            raise ValueError("truncated TWP4 metadata")

        def section(tag):
            offset, size = sections[tag]
            return memoryview(body)[offset - 164 : offset - 164 + size]

        self.meta = json.loads(bytes(section(8)))
        for key in (
            "id",
            "task",
            "instruction",
            "row_layout",
            "action_semantics",
            "color_order",
            "padding_action_zero_dims",
            "image_codec",
            "image_encoding",
            "cameras",
            "image_shapes",
        ):
            if self.meta.get(key) != item.get(key):
                raise ValueError(f"TWP4 episode/manifest mismatch: {key}")
        self.states = np.frombuffer(section(7), "<f4").reshape(n, ds)
        self.actions = np.frombuffer(section(2), "<f4").reshape(n, da)
        if spec.get("action_semantics_version") == "absolute_qpos_binary_gripper_v1":
            if (da, ds) != (8, 8) or not np.isin(self.actions[:, -1], [0, 1]).all():
                raise ValueError("Expected binary gripper targets")
        times = np.frombuffer(section(9), "<f8")
        if not all(np.isfinite(x).all() for x in (self.states, self.actions, times)):
            raise ValueError("nonfinite TWP4 numeric data")
        sizes = np.frombuffer(section(1), "<u4")
        if np.any(sizes == 0) or int(sizes.sum(dtype=np.uint64)) != self.jpeg_size:
            raise ValueError("invalid TWP4 image lengths")
        self.offsets = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
        self.id, self.task, self.cameras = (item["id"], item["task"], nc)
        self.prompts = [item["instruction"]]
        self.qpos = self.states
        self.payload_end = cursor
        self.resident_bytes = len(body) + self.offsets.nbytes

    def images(self, frame, cameras, color_order):
        return self.images_many([frame], cameras, color_order)[0]

    def images_many(self, frames, cameras, color_order):
        if color_order != "rgb" or not cameras or any(not 0 <= c < self.cameras for c in cameras):
            raise ValueError("invalid batched camera request")
        spans = []
        for frame in frames:
            if not 0 <= frame < len(self.states):
                raise ValueError("frame out of range")
            first, last = (
                int(frame) * self.cameras + min(cameras),
                int(frame) * self.cameras + max(cameras) + 1,
            )
            spans.append(tuple(map(int, (self.offsets[first], self.offsets[last]))))
        blobs = self.file.read_many([(self.jpeg_start + lo, self.jpeg_start + hi) for lo, hi in spans])
        if len(blobs) != len(spans):
            raise ValueError("batched image count mismatch")
        return [
            self._decode(blob, int(frame), cameras, lo, hi)
            for blob, frame, (lo, hi) in zip(blobs, frames, spans)
        ]

    def _decode(self, blob, frame, cameras, lo, hi):
        if len(blob) != hi - lo:
            raise ValueError("truncated TWP4 image range")
        result = []
        for c in cameras:
            i = frame * self.cameras + c
            start, end = self.offsets[i : i + 2] - lo
            with Image.open(io.BytesIO(blob[start:end])) as im:
                role = self.meta["cameras"][c]
                shape = self.meta["image_shapes"][role]
                if (
                    im.mode != "RGB"
                    or im.format != self.meta["image_codec"].upper()
                    or [im.height, im.width, 3] != shape
                    or (im.width * im.height > 16 * 2**20)
                ):
                    raise ValueError("TWP4 image geometry/codec mismatch")
                result.append(np.array(im))
        return result


class Twp4Dataset(TwpDataset):
    def __init__(self, runtime, *, options, cache_bytes, indexed=True):
        if not indexed:
            raise ValueError("TWP4 requires indexed_reads=true")
        self.runtime, self.asset, self.cache_bytes = (runtime, "training_data", cache_bytes)
        blobs = []
        for name in ("manifest.jsonl", "spec.json", "tasks.json"):
            with runtime.open_asset(self.asset, name) as f:
                blobs.append(f.read())
        if hashlib.sha256(blobs[0]).hexdigest() != options["manifest_sha256"]:
            raise ValueError("TWP4 manifest SHA256 mismatch")
        self.spec = json.loads(blobs[1])
        if self.spec.get("format") != "RPL-TWP4" or self.spec.get("version") != 4:
            raise ValueError("requires RPL-TWP4 spec")
        for key in ("action_semantics", "action_shift", "color_order", "row_layout"):
            if self.spec.get(key) != options[key]:
                raise ValueError(f"TWP4 spec/config mismatch: {key}")
        if self.spec["color_order"] != "rgb":
            raise ValueError("TWP4 reader supports RGB")
        contract_keys = ("fps", "action_semantics_version", "state_semantics", "gripper_convention")
        for key in contract_keys:
            if key in options and self.spec.get(key) != options[key]:
                raise ValueError(f"TWP4 spec/config mismatch: {key}")
        self.color_order = self.spec["color_order"]
        episodes = [json.loads(line) for line in blobs[0].splitlines() if line.strip()]
        tasks = {
            task["id"]: task.get("instructions", [task.get("instruction")])
            for task in json.loads(blobs[2])
        }
        if not episodes or len({e["id"] for e in episodes}) != len(episodes):
            raise ValueError("empty or duplicate TWP4 inventory")
        for e in episodes:
            path = PurePosixPath(e["path"])
            if path.is_absolute() or ".." in path.parts or ":" in e["path"]:
                raise ValueError("TWP4 path must be relative to the dataset asset")
            if (
                type(e["frames"]) is not int
                or e["frames"] < 1
                or e["instruction"] not in tasks.get(e["task"], [])
                or (not e["instruction"].strip())
            ):
                raise ValueError("invalid TWP4 frame/task inventory")
            for key in ("action_semantics", "row_layout", "color_order", "padding_action_zero_dims"):
                if e.get(key) != options[key]:
                    raise ValueError(f"TWP4 manifest/config mismatch: {key}")
            for key in contract_keys:
                if key in options and e.get(key) != options[key]:
                    raise ValueError(f"TWP4 manifest/config mismatch: {key}")
            if set(e["cameras"]) != set(self.spec["cameras"]):
                raise ValueError("TWP4 camera inventory mismatch")
            e.update(episode_id=e["id"], task_key=e["task"], n_frames=e["frames"])
        if options.get("tasks"):
            if not set(options["tasks"]) <= set(tasks):
                raise ValueError("unknown TWP4 task filter")
            episodes = [e for e in episodes if e["task"] in options["tasks"]]
        if not episodes:
            raise ValueError("empty TWP4 task selection")
        ordering = options.get("episode_order", "suite")
        if ordering == "suite":
            order = options["suite_order"]
            if len(set(order)) != len(order) or not {e["suite"] for e in episodes} <= set(order):
                raise ValueError("suite_order must cover all selected suites exactly once")
            self.episodes = sorted(
                episodes, key=lambda e: (order.index(e["suite"]), e["episode_index"])
            )
        elif ordering == "episode_index":
            if "suite_order" in options or len({e["episode_index"] for e in episodes}) != len(episodes):
                raise ValueError("episode_index ordering requires unique indices and no suite_order")
            self.episodes = sorted(episodes, key=lambda e: e["episode_index"])
        elif ordering == "manifest":
            self.episodes = episodes
        else:
            raise ValueError("unsupported episode_order")
        self.cameras = self.camera_roles = list(self.episodes[0]["cameras"])
        if any(e["cameras"] != self.cameras for e in episodes):
            raise ValueError("inconsistent TWP4 camera order")
        self.ends = np.cumsum([e["frames"] for e in self.episodes], dtype=np.int64)
        self.total = int(self.ends[-1])
        ordered_ids = [episode["episode_id"] for episode in self.episodes]
        self.fingerprint = hashlib.sha256(
            b"\x00".join(blobs) + json.dumps(ordered_ids).encode()
        ).digest()
        self.cache, self.resident_bytes = (OrderedDict(), 0)
        self._lock, self._loading = (threading.Lock(), {})

    def select(self, indices, *, split):
        indices = list(map(int, indices))
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(i < 0 or i >= len(self.episodes) for i in indices)
        ):
            raise ValueError("invalid episode selection")
        selected = copy.copy(self)
        selected.episodes = [self.episodes[i] for i in indices]
        selected.ends = np.cumsum([e["frames"] for e in selected.episodes], dtype=np.int64)
        selected.total = int(selected.ends[-1])
        selected.fingerprint = hashlib.sha256(
            self.fingerprint + json.dumps([split, indices]).encode()
        ).digest()
        selected.cache, selected.resident_bytes = (OrderedDict(), 0)
        selected._lock, selected._loading = (threading.Lock(), {})
        return selected

    def _load_episode(self, index):
        item = self.episodes[index]
        return IndexedEpisode(
            EpisodeFile(self.runtime.asset_path(self.asset, item["path"])),
            item,
            self.spec,
            self.cache_bytes,
        )
