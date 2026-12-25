"""Write TWP trajectories and derive training statistics."""

import copy
import hashlib
import io
import json
import math
import struct
from collections import defaultdict

import numpy as np
import yaml
from PIL import Image

from .episode_split import split_episodes
from .epoch_sampling import EpochWindowSampler
from .selection import mix_episodes, read_index

HEADER = struct.Struct("<4s10I")
ENTRY = struct.Struct("<IQQ")
LENGTHS, ACTIONS, PAYLOAD, STATES, META, TIMESTAMPS = 1, 2, 4, 7, 8, 9


def encode(states, actions, timestamps, images, metadata, episode_index):
    states, actions = [np.ascontiguousarray(x, dtype="<f4") for x in (states, actions)]
    timestamps = np.ascontiguousarray(timestamps, dtype="<f8")
    if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions) or not len(states):
        raise ValueError("independent [T,state_dim]/[T,action_dim] arrays required")
    n = len(states)
    if timestamps.shape != (n,) or not all(np.isfinite(x).all() for x in (states, actions, timestamps)):
        raise ValueError("invalid numeric arrays")
    cameras = metadata["cameras"]
    if not cameras or len(set(cameras)) != len(cameras) or set(images) != set(cameras):
        raise ValueError("camera inventory mismatch")
    if not isinstance(metadata.get("instruction"), str) or not metadata["instruction"].strip():
        raise ValueError("each episode must include its original instruction")
    lengths, payload = encode_images(images, cameras, n, metadata)
    sections = [
        (META, json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode()),
        (STATES, states.tobytes()),
        (ACTIONS, actions.tobytes()),
        (TIMESTAMPS, timestamps.tobytes()),
        (LENGTHS, lengths),
        (PAYLOAD, payload),
    ]
    pre = HEADER.pack(
        b"TWP4",
        4,
        len(sections),
        episode_index,
        n,
        len(cameras),
        actions.shape[1],
        states.shape[1],
        0,
        0,
        0,
    )
    offset = HEADER.size + ENTRY.size * len(sections)
    table = []
    for tag, blob in sections:
        table.append(ENTRY.pack(tag, offset, len(blob)))
        offset += len(blob)
    return pre + b"".join(table) + b"".join(blob for _, blob in sections)


def split(rows, settings):
    if settings["validation_fraction"] == 0:
        return range(len(rows)), []
    return split_episodes(
        [dict(task_key=row["task"], episode_id=row["id"]) for row in rows], **settings
    )


def prepare_twp(source, assets, config, template):
    """Index an existing TWP4 dataset without transcoding the camera streams."""
    from .twp4 import Twp4Dataset

    if template["format"] != "rpl_twp4" or template.get("mix"):
        raise ValueError("--twp requires an unmixed TWP4 recipe")
    if template.get("normalization_scope", "train") != "train":
        raise ValueError("An unmixed TWP4 dataset uses training episodes for normalization")
    source = source.resolve(strict=True)
    root = assets.paths["training_data"]
    if root.parent.exists():
        raise FileExistsError(root.parent)
    manifest = (source / "manifest.jsonl").read_bytes()
    template.update(dataset=config["dataset"], manifest_sha256=hashlib.sha256(manifest).hexdigest())
    reader = copy.copy(assets)
    reader.paths = dict(assets.paths, training_data=source)
    ds = Twp4Dataset(reader, options=template, cache_bytes=template["cache_mib"] * 2**20)
    for key in ("state_dim", "action_dim"):
        if ds.spec[key] != template[key]:
            raise ValueError(f"TWP4 spec/config mismatch: {key}")
    if ds.camera_roles != template["camera_roles"]:
        raise ValueError("TWP4 camera order does not match camera_roles")
    rows = ds.episodes
    train, val = split(rows, template["episode_split"])
    template["expected_task_count"] = len({r["task"] for r in rows})
    values = {"state": [], "action": []}
    for i in train:
        ep = ds.episode(i)
        values["state"].append(ep.states)
        values["action"].append(ep.actions)
    total = sum(rows[i]["frames"] for i in train)
    root.parent.mkdir(parents=True)
    root.symlink_to(source, target_is_directory=True)
    write_training_assets(template, config, assets, rows, train, val, values, train, total)


def prepare(index, assets, config, template, extra_index=None):
    """Select trajectories first, then split whole episodes and fit normalization."""
    root = assets.paths["training_data"]
    rows = read_index(index)
    subset = template.get("tasks")
    if subset:
        missing = set(subset) - {row["task"] for row in rows}
        if missing:
            raise ValueError(f"Tasks missing from the base index: {sorted(missing)}")
        rows = [row for row in rows if row["task"] in subset]
    base_count = len(rows)
    mix = template.get("mix")
    if bool(mix) != bool(extra_index):
        raise ValueError("Provide --extra-index exactly when the data template specifies mix")
    if mix:
        if template.get("episode_order") != "manifest" or template["format"] != "rpl_twp4":
            raise ValueError("Episode mixing uses TWP4 in manifest order")
        rows = mix_episodes(rows, read_index(extra_index), mix)
    if template["format"] == "robotwin_twp3":
        return prepare_robotwin(rows, assets, template, config)
    ordering = template.get("episode_order", "suite")
    if ordering == "suite":
        rows.sort(key=lambda r: (template["suite_order"].index(r["suite"]), r["episode_index"]))
    elif ordering == "episode_index":
        rows.sort(key=lambda r: r["episode_index"])
    train, val = split(rows, template["episode_split"])
    scope = template.get("normalization_scope", "train")
    if scope not in ("train", "base"):
        raise ValueError("TWP4 normalization uses train or base episodes")
    if scope == "base" and not mix:
        raise ValueError("Base normalization requires an augmentation index")
    stats_indices = [i for i in train if scope == "train" or i < base_count]
    cameras = template["camera_roles"]
    common = {
        k: template[k]
        for k in [
            "action_semantics",
            "action_shift",
            "color_order",
            "row_layout",
            "padding_action_zero_dims",
            "fps",
            "action_semantics_version",
            "state_semantics",
            "gripper_convention",
        ]
        if k in template
    }
    common["cameras"] = cameras
    spec = dict(
        common,
        format="RPL-TWP4",
        version=4,
        action_dim=template["action_dim"],
        state_dim=template["state_dim"],
    )
    values = {"state": [], "action": []}
    tasks = defaultdict(set)
    manifest = []
    train_set, stats_set = set(train), set(stats_indices)
    train_windows = 0
    if root.parent.exists():
        raise FileExistsError(f"Choose a fresh data_root. Found {root.parent}")
    (root / "episodes").mkdir(parents=True)
    for i, row in enumerate(rows):
        with np.load(row["npz"], allow_pickle=False) as episode:
            images = {k: episode[k] for k in cameras}
            s, a = episode["state"], episode["action"]
            if s.shape != (len(a), spec["state_dim"]) or a.shape != (len(s), spec["action_dim"]):
                raise ValueError(f"Wrong state/action dimensions in {row['id']}")
            if (
                spec.get("action_semantics_version") == "absolute_qpos_binary_gripper_v1"
                and not np.isin(a[:, -1], [0, 1]).all()
            ):
                raise ValueError(f"Expected a binary gripper action in {row['id']}")
            if i in train_set:
                train_windows += len(s)
            if i in stats_set:
                for key, array in zip(values, (s, a)):
                    values[key].append(array.astype(np.float32))
            tasks[row["task"]].add(row["instruction"])
            item = {
                k: row[k]
                for k in ("id", "task", "instruction", "episode_index", "suite", "category")
                if k in row
            }
            item.update(
                common,
                frames=len(s),
                image_codec="jpeg",
                image_encoding=dict(quality=95, subsampling=0, optimize=False, progressive=False),
                image_shapes={k: list(v.shape[1:]) for k, v in images.items()},
            )
            body = encode(s, a, episode["timestamp"], images, item, row["episode_index"])
        item.update(
            path=f"episodes/{i:06d}.twp", bytes=len(body), sha256=hashlib.sha256(body).hexdigest()
        )
        (root / item["path"]).write_bytes(body)
        manifest.append(json.dumps(item, sort_keys=True) + "\n")
    (root / "spec.json").write_text(json.dumps(spec))
    (root / "tasks.json").write_text(
        json.dumps([dict(id=k, instructions=sorted(v)) for k, v in tasks.items()])
    )
    raw = "".join(manifest).encode()
    (root / "manifest.jsonl").write_bytes(raw)
    template.update(
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        dataset=config["dataset"],
        expected_task_count=len(tasks),
    )
    write_training_assets(
        template, config, assets, rows, train, val, values, stats_indices, train_windows
    )


def write_training_assets(template, config, assets, rows, train, val, values, stats_indices, total):
    root = assets.paths["training_data"]
    stats = {}
    for key, parts in values.items():
        x = np.concatenate(parts).astype(np.float64)
        stats[key] = {
            "default": {
                "global_" + name: getattr(x, name)(axis=0).tolist()
                for name in ["mean", "std", "min", "max"]
            }
        }
    scope = template.get("normalization_scope", "train")
    stats.update(
        num_episodes=len(stats_indices),
        num_transition=len(x),
        provenance=dict(
            normalization_scope="train_only" if scope == "train" else scope,
            normalization_episode_ids=[rows[i]["id"] for i in stats_indices],
            manifest_sha256=template["manifest_sha256"],
            episode_split=template["episode_split"],
            train_episode_ids=[rows[i]["id"] for i in train],
            validation_episode_ids=[rows[i]["id"] for i in val],
        ),
    )
    template["expected_windows"] = total
    t = config["training"]
    order = EpochWindowSampler(total, t["global_batch"], t["seed"])
    epochs = t["epochs"] or math.ceil(t["steps"] / order.steps_per_epoch)
    orders = dict(
        total=total,
        seed=t["seed"],
        global_batch=t["global_batch"],
        tail=order.tail,
        epoch_hashes={
            str(i): hashlib.sha256(order.permutation(i).astype("<i8").tobytes()).hexdigest()
            for i in range(epochs)
        },
    )
    template["epoch_order_asset"] = "epoch_orders"
    for key, path, content in [
        ("stats", "normalization", stats),
        ("epoch_order", "epoch_orders", orders),
    ]:
        blob = json.dumps(content, sort_keys=True).encode()
        assets.paths[path].write_bytes(blob)
        template[key + "_sha256"] = hashlib.sha256(blob).hexdigest()
    dest = root.parent / "dataset.yaml"
    dest.write_text(yaml.safe_dump(template, sort_keys=False))
    print(dest)


def encode_images(images, cameras, n, metadata):
    codec = metadata.get("image_codec")
    if metadata.get("color_order") != "rgb" or codec not in ("png", "jpeg"):
        raise ValueError("explicit RGB PNG/JPEG codec required")
    options = {"compress_level": 1}
    if codec == "jpeg":
        options = dict(metadata.get("image_encoding", {}))
        if (
            set(options) != {"quality", "subsampling", "optimize", "progressive"}
            or type(options["quality"]) is not int
            or not 1 <= options["quality"] <= 100
            or options["subsampling"] not in (0, 1, 2)
            or type(options["optimize"]) is not bool
            or type(options["progressive"]) is not bool
        ):
            raise ValueError("JPEG requires explicit valid encoding parameters")
    blobs, lengths = [], []
    for t in range(n):
        for camera in cameras:
            array = images[camera]
            if (
                array.dtype != np.uint8
                or array.ndim != 4
                or array.shape[0] != n
                or array.shape[-1] != 3
            ):
                raise ValueError("images must be uint8 [T,H,W,3]")
            frame = io.BytesIO()
            Image.fromarray(array[t]).save(frame, format=codec.upper(), **options)
            b = frame.getvalue()
            blobs.append(b)
            lengths.append(len(b))
    return np.asarray(lengths, dtype="<u4").tobytes(), b"".join(blobs)


def prepare_robotwin(rows, assets, template, config):
    root = assets.paths["training_data"]
    if root.parent.exists():
        raise FileExistsError(root.parent)
    roles = template["camera_roles"]
    rows.sort(key=lambda x: x["id"])
    train, val = split(rows, template["episode_split"])
    scope = template.get("normalization_scope", "train")
    if scope not in ("all", "train"):
        raise ValueError("RoboTwin normalization uses all or train episodes")
    stats_indices = range(len(rows)) if scope == "all" else train
    keep = set(stats_indices)
    values = {"state": [], "action": []}
    manifest = []
    root.mkdir(parents=True)
    for i, row in enumerate(rows):
        ident = row["id"]
        if type(ident) is not int or not 0 <= ident <= 999999:
            raise ValueError("RoboTwin needs integer IDs from 0 to 999999")
        prompt = row["instruction"].encode("utf-8")
        if not prompt.strip():
            raise ValueError(f"Empty seen instruction for {ident}")
        with np.load(row["npz"], allow_pickle=False) as ep:
            qpos = np.ascontiguousarray(ep["qpos"], dtype="<f4")
            if (
                qpos.shape != (len(qpos), template["state_dim"])
                or len(qpos) < 2
                or not np.isfinite(qpos).all()
            ):
                raise ValueError(f"Expected finite joint positions in episode {ident}")
            if i in keep:
                values["state"].append(qpos[:-1])
                values["action"].append(qpos[1:])
            lengths, images = encode_images(
                {k: ep[k] for k in roles},
                roles,
                len(qpos),
                dict(
                    color_order="rgb",
                    image_codec="jpeg",
                    image_encoding=dict(quality=95, subsampling=0, optimize=False, progressive=False),
                ),
            )
        sections = [
            (1, lengths),
            (2, qpos.tobytes()),
            (3, struct.pack("<II", 1, len(prompt)) + prompt),
            (6, b""),
            (4, images),
            (5, b""),
        ]
        head = struct.pack(
            "<4s9I", b"TWP3", 3, len(sections), ident, len(qpos), len(roles), qpos.shape[1], 0, 0, 0
        )
        offset = len(head) + ENTRY.size * len(sections)
        with (root / f"episode_{ident:06d}.twp").open("wb") as f:
            f.write(head)
            for tag, data in sections:
                f.write(ENTRY.pack(tag, offset, len(data)))
                offset += len(data)
            for _, data in sections:
                f.write(data)
        manifest.append(
            dict(
                episode_id=ident,
                n_frames=len(qpos),
                task_key=row["task"],
                payload_end=offset,
                instruction=row["instruction"],
            )
        )
    raw = json.dumps(dict(episodes=manifest), sort_keys=True).encode()
    (root / "MANIFEST.json").write_bytes(raw)
    (root / "spec.json").write_text(
        json.dumps(dict(cameras=roles, camera_roles=roles, color_order="rgb"))
    )
    template.update(
        dataset=config["dataset"],
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        expected_task_count=len({r["task"] for r in rows}),
    )
    total = sum(manifest[i]["n_frames"] - 1 for i in train)
    write_training_assets(template, config, assets, rows, train, val, values, stats_indices, total)
