import hashlib
import io
import json
import struct
import threading
from collections import OrderedDict
from concurrent.futures import Future

import numpy as np


class EpisodeFile:
    """One file handle per window, shared by all sampled frames in that window."""

    def __init__(self, path):
        self.path = path

    def read(self, start, end):
        return self.read_many([(start, end)])[0]

    def read_many(self, ranges):
        with self.path.open("rb") as stream:
            chunks = []
            for start, end in ranges:
                stream.seek(start)
                chunk = stream.read(end - start)
                if len(chunk) != end - start:
                    raise ValueError(f"Truncated TWP file: {self.path.name}")
                chunks.append(chunk)
            return chunks


class Episode:
    def __init__(self, ident, actions, cameras, payload, sizes, prompts, payload_end):
        self.id, self.qpos, self.cameras = (ident, actions, cameras)
        self.payload, self.prompts, self.payload_end = (payload, prompts, payload_end)
        self.offsets = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))

    def image(self, frame, camera, color_order):
        from PIL import Image

        if not 0 <= frame < len(self.qpos) or not 0 <= camera < self.cameras:
            raise ValueError("TWP image index out of range")
        index = frame * self.cameras + camera
        with Image.open(
            io.BytesIO(self.payload[self.offsets[index] : self.offsets[index + 1]])
        ) as image:
            if image.width * image.height > 16 * 2**20:
                raise ValueError("TWP image too large")
            pixels = np.asarray(image.convert("RGB"))
        if color_order == "bgr_baked":
            pixels = pixels[..., ::-1]
        elif color_order != "rgb":
            raise ValueError("unknown TWP color order")
        return Image.fromarray(np.ascontiguousarray(pixels))


def read_episode_index(file, *, expected_id, payload_end, max_bytes=512 * 2**20):
    header = file.read(0, 160)
    if len(header) != 160 or header[:4] != b"TWP3":
        raise ValueError("expected TWP3 index")
    version, count, ident, frames, cams, dim, rows, length, width = struct.unpack("<9I", header[4:40])
    if version != 3 or count != 6 or ident != expected_id or (min(frames, cams, dim) < 1):
        raise ValueError("invalid TWP identity/geometry")
    sections, cursor = ({}, 160)
    for i, tag in enumerate((1, 2, 3, 6, 4, 5)):
        actual, offset, size = struct.unpack_from("<IQQ", header, 40 + i * 20)
        if actual != tag or offset != cursor:
            raise ValueError("TWP sections must be contiguous, with unseen after payload")
        sections[tag] = (offset, size)
        cursor += size
    end = sum(sections[4])
    if (
        end != payload_end
        or end > max_bytes
        or sections[1][1] != frames * cams * 4
        or (sections[2][1] != frames * dim * 4)
        or (sections[6][1] != rows * length * width * 2)
    ):
        raise ValueError("invalid TWP index geometry")
    metadata_end = sum(sections[3])
    body = file.read(160, metadata_end)
    if len(body) != metadata_end - 160:
        raise ValueError("truncated TWP index")

    def section(tag):
        offset, size = sections[tag]
        return memoryview(body)[offset - 160 : offset - 160 + size]

    sizes = np.frombuffer(section(1), dtype="<i4")
    qpos = np.frombuffer(section(2), dtype="<f4").reshape(frames, dim)
    if (
        np.any(sizes <= 0)
        or sizes.astype(np.int64).sum() != sections[4][1]
        or (not np.isfinite(qpos).all())
    ):
        raise ValueError("invalid TWP JPEG sizes or states")
    seen = section(3)
    if len(seen) < 4:
        raise ValueError("missing training instructions")
    n = struct.unpack_from("<I", seen)[0]
    if not n or 4 + 4 * n > len(seen):
        raise ValueError("invalid training instruction table")
    lengths = struct.unpack_from(f"<{n}I", seen, 4)
    pos, prompts = (4 + 4 * n, [])
    if pos + sum(lengths) != len(seen):
        raise ValueError("invalid training instruction lengths")
    for size in lengths:
        prompts.append(bytes(seen[pos : pos + size]).decode("utf-8"))
        pos += size
    if any(not s.strip() for s in prompts):
        raise ValueError("empty training instruction")
    ep = IndexedEpisode(ident, qpos, cams, None, sizes, prompts, end)
    ep.file, ep.jpeg_start = (file, sections[4][0])
    ep.resident_bytes = len(body) + ep.offsets.nbytes
    return ep


class IndexedEpisode(Episode):
    def images(self, frame, cameras, color_order):
        return self.images_many([frame], cameras, color_order)[0]

    def images_many(self, frames, cameras, color_order):
        if not cameras or not all(0 <= c < self.cameras for c in cameras):
            raise ValueError("TWP camera index out of range")
        indices, spans = [], []
        for frame in frames:
            if not 0 <= frame < len(self.qpos):
                raise ValueError("TWP frame index out of range")
            first = int(frame) * self.cameras + min(cameras)
            last = int(frame) * self.cameras + max(cameras) + 1
            indices.append((first, last))
            spans.append(
                (self.jpeg_start + int(self.offsets[first]), self.jpeg_start + int(self.offsets[last]))
            )
        result = []
        for blob, (first, last) in zip(self.file.read_many(spans), indices, strict=True):
            sizes = np.diff(self.offsets[first : last + 1])
            view = Episode(
                self.id, self.qpos[:1], last - first, blob, sizes, self.prompts, self.payload_end
            )
            result.append([view.image(0, c - min(cameras), color_order) for c in cameras])
        return result


class TwpDataset:
    """Bounded episode cache and globally deterministic transition sampling."""

    def __init__(
        self, runtime, *, asset="training_data", tasks=None, cache_bytes=512 * 2**20, indexed=True
    ):
        self.runtime, self.asset, self.cache_bytes = (runtime, asset, cache_bytes)
        if not indexed:
            raise ValueError("TWP3 requires indexed_reads=true")
        self._lock, self._loading = (threading.Lock(), {})
        blobs = []
        for file in ("MANIFEST.json", "spec.json"):
            with runtime.open_asset(asset, file) as f:
                blobs.append(f.read())
        manifest, self.spec = [json.loads(b) for b in blobs]
        episodes = [
            e
            for e in manifest["episodes"]
            if not e.get("bad_jpeg", 0) and (not e.get("nonfinite_actions", 0))
        ]
        if tasks:
            if not set(tasks) <= {e["task_key"] for e in episodes}:
                raise ValueError("unknown TWP task filter")
            episodes = [e for e in episodes if e["task_key"] in tasks]
        self.episodes = sorted(episodes, key=lambda e: e["episode_id"])
        if not self.episodes or len({e["episode_id"] for e in episodes}) != len(episodes):
            raise ValueError("empty or duplicate TWP episode inventory")
        if any(
            type(e["episode_id"]) is not int or e["episode_id"] < 0 or e["n_frames"] < 2
            for e in episodes
        ):
            raise ValueError("invalid TWP episode inventory")
        self.ends = np.cumsum([e["n_frames"] - 1 for e in self.episodes], dtype=np.int64)
        self.total = int(self.ends[-1])
        self.cameras = self.spec["cameras"]
        self.camera_roles = self.spec["camera_roles"]
        if len(self.cameras) != len(self.camera_roles) or len(set(self.camera_roles)) != len(
            self.camera_roles
        ):
            raise ValueError("invalid TWP camera roles")
        self.color_order = self.spec.get("color_order")
        if self.color_order not in ("rgb", "bgr_baked"):
            raise ValueError("spec must declare rgb or bgr_baked color_order")
        ordered_ids = [episode["episode_id"] for episode in self.episodes]
        self.fingerprint = hashlib.sha256(
            b"\x00".join(blobs) + json.dumps(ordered_ids).encode()
        ).digest()
        self.cache, self.resident_bytes = (OrderedDict(), 0)

    def select(self, indices, *, split):
        """Independent bounded cache and identity for an episode-only subset."""
        import copy

        selected = copy.copy(self)
        indices = list(map(int, indices))
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(i < 0 or i >= len(self.episodes) for i in indices)
        ):
            raise ValueError("invalid episode selection")
        selected.episodes = [self.episodes[i] for i in indices]
        selected.ends = np.cumsum([e["n_frames"] - 1 for e in selected.episodes], dtype=np.int64)
        selected.total = int(selected.ends[-1])
        selected.fingerprint = hashlib.sha256(
            self.fingerprint
            + json.dumps(
                {"split": split, "episodes": [e["episode_id"] for e in selected.episodes]},
                sort_keys=True,
            ).encode()
        ).digest()
        selected.cache, selected.resident_bytes = (OrderedDict(), 0)
        selected._lock, selected._loading = (threading.Lock(), {})
        return selected

    def episode(self, index):
        with self._lock:
            if index in self.cache:
                self.cache.move_to_end(index)
                return self.cache[index]
            pending = self._loading.get(index)
            owner = pending is None
            if owner:
                pending = self._loading[index] = Future()
        if not owner:
            return pending.result()
        try:
            ep = self._load_episode(index)
            size = getattr(ep, "resident_bytes", ep.payload_end)
            with self._lock:
                while self.cache and self.resident_bytes + size > self.cache_bytes:
                    _, old = self.cache.popitem(last=False)
                    self.resident_bytes -= getattr(old, "resident_bytes", old.payload_end)
                self.cache[index] = ep
                self.resident_bytes += size
                self._loading.pop(index)
                pending.set_result(ep)
            return ep
        except BaseException as exc:
            with self._lock:
                self._loading.pop(index, None)
                pending.set_exception(exc)
            raise

    def _load_episode(self, index):
        item = self.episodes[index]
        file = f"episode_{item['episode_id']:06d}.twp"
        ep = read_episode_index(
            EpisodeFile(self.runtime.asset_path(self.asset, file)),
            expected_id=item["episode_id"],
            max_bytes=self.cache_bytes,
            payload_end=item["payload_end"],
        )
        if (
            len(ep.qpos) != item["n_frames"]
            or ep.cameras != len(self.cameras)
            or ep.payload_end != item["payload_end"]
        ):
            raise ValueError("TWP episode differs from manifest/spec")
        return ep

    def window(self, position):
        if not 0 <= position < self.total:
            raise ValueError("TWP transition index out of range")
        index = int(np.searchsorted(self.ends, position, side="right"))
        start = int(position - (self.ends[index - 1] if index else 0))
        return (self.episode(index), start)
