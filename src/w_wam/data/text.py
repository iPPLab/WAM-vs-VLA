"""Instruction rows shared by TWP3 and TWP4 training snapshots."""

import json

import numpy as np

from comparison.bundle import sha256

DEFAULT_PROMPT = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)


def format_prompt(task: str) -> str:
    return DEFAULT_PROMPT.format(task=task)


def verify_table(directory):
    checks = json.loads((directory / "checksums.json").read_text())
    meta = json.loads((directory / "meta.json").read_text())
    if not meta.get("source") or not meta.get("manifest_sha256"):
        raise ValueError("Unversioned text cache. Move text/ aside and run compare cache-text.")
    index = "rows.i32" if meta["granularity"] == "seen0" else "task_to_row.json"
    for name in ("meta.json", "texts.json", "emb.f16", "mask.u8", index):
        if sha256(directory / name) != checks.get(name):
            raise ValueError(f"Text cache checksum mismatch: {name}")
    if meta["template"] != DEFAULT_PROMPT or meta["dtype"] != "float16":
        raise ValueError("Wrong UMT5 prompt template or storage type")
    if meta["emb_sha256"] != checks["emb.f16"] or meta["mask_sha256"] != checks["mask.u8"]:
        raise ValueError("Text manifest disagrees with checksums")
    return meta


class TextTable:
    """Map embeddings once per process. Pages are shared by the OS across workers."""

    def __init__(self, directory, episodes, *, twin, length, width, manifest, verified=None):
        self.meta = verified if verified is not None else verify_table(directory)
        if self.meta["manifest_sha256"] != manifest:
            raise ValueError("Text cache and episode manifest differ")
        if self.meta["granularity"] != ("seen0" if twin else "instruction"):
            raise ValueError("Text granularity differs from the episode format")
        if (self.meta["max_len"], self.meta["d_model"]) != (length, width):
            raise ValueError("Text table geometry mismatch")
        self.context_len, self.d_model = length, width
        texts = json.loads((directory / "texts.json").read_text())
        count = self.meta["n_rows"]
        if count < 1 or len(texts) != count or len(set(texts)) != count:
            raise ValueError("Expected unique UMT5 prompts")
        self.texts = texts
        self.rows = {}
        index = {text: i for i, text in enumerate(texts)}
        if twin:
            rows = np.fromfile(directory / "rows.i32", dtype="<i4")
        for episode in episodes:
            ident = episode["episode_id"]
            prompt = format_prompt(episode["instruction"])
            if twin and not 0 <= ident < len(rows):
                raise ValueError(f"Missing text index for episode {ident}")
            row = int(rows[ident]) if twin else index.get(prompt, -1)
            if not 0 <= row < count or texts[row] != prompt:
                raise ValueError(f"Wrong instruction row for episode {ident}")
            self.rows[ident] = row

        self.embeddings = np.memmap(directory / "emb.f16", mode="r", dtype="<f2").reshape(
            count, length, width
        )
        self.masks = np.memmap(directory / "mask.u8", mode="r", dtype=np.uint8).reshape(count, length)

    def context(self, episode):
        row = self.rows[episode.id]
        if not episode.prompts or format_prompt(episode.prompts[0]) != self.texts[row]:
            raise ValueError(f"Text cache differs from episode {episode.id}")
        context = self.embeddings[row].astype(np.float32)
        mask = self.masks[row]
        if not np.isfinite(context).all() or mask.max() > 1:
            raise ValueError(f"Corrupt UMT5 row {row}")
        context[mask == 0] = 0
        return context
