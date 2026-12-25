from concurrent.futures import ThreadPoolExecutor

import numpy as np

from comparison.data.canvas import (
    compose_multicamera_canvas,
    compose_robocasa_canvas,
    compose_robotwin_canvas,
)
from comparison.data.windows import Windows, sample_keys

from .text import TextTable


class WWAMData(Windows):
    def __init__(self, config, runtime):
        t = config["training"]
        o = t["data"]
        architecture = config["model"]["architecture"]
        super().__init__(
            config, runtime, architecture["proprio_dim"], architecture["action"]["action_dim"]
        )
        if not self.twp4 and (o["action_semantics"] != "absolute_qpos" or o["action_shift"] != 1):
            raise ValueError("TWP3 requires absolute qpos with action_shift=1")
        if self.twp4 and (
            o["action_shift"] != 0
            or o["row_layout"] not in ("lerobot_transition", "aligned_transition")
        ):
            raise ValueError("TWP4 transition rows require action_shift=0")
        if o["sampling"] != "full_window_shuffle":
            raise ValueError("requires full-window epoch sampling")
        if t["epoch_semantics"] != "full_window_pass":
            raise ValueError("invalid epoch semantics")
        self.horizon = t["action_horizon"]
        self.offsets = np.asarray(o["observation_offsets"])
        if (
            self.offsets.ndim != 1
            or self.offsets.dtype.kind not in "iu"
            or len(self.offsets) < 5
            or (len(self.offsets) - 1) % 4
            or self.horizon % (len(self.offsets) - 1)
            or (
                self.offsets.tolist()
                != list(range(0, self.horizon + 1, self.horizon // (len(self.offsets) - 1)))
            )
        ):
            raise ValueError("video offsets must uniformly span the horizon with 1+4k frames")
        image = o["image_preprocessing"]
        self.image = image
        self.layout = image.get("layout", "robotwin")
        if self.layout == "robotwin" and {k: v for k, v in image.items() if k != "layout"} != {
            "training": "float_bilinear_antialias",
            "deployment": "pil_bilinear",
            "height": 384,
            "width": 320,
            "augmentation": False,
        }:
            raise ValueError("unsupported RoboTwin preprocessing")
        if self.layout != "robotwin":
            if (
                self.layout not in ("horizontal", "vertical", "robocasa")
                or set(image)
                != {
                    "layout",
                    "training",
                    "deployment",
                    "augmentation",
                    "height",
                    "width",
                    "camera_height",
                    "camera_width",
                }
                or image["training"] != "float_bilinear_antialias"
                or (image["deployment"] != "pil_bilinear")
                or (image["augmentation"] is not False)
            ):
                raise ValueError("unsupported image preprocessing")
            h, w = (image["camera_height"], image["camera_width"])
            cams = len(o["camera_roles"])
            expected = (h, w * cams) if self.layout == "horizontal" else (h * cams, w)
            if self.layout == "robocasa":
                if o["camera_roles"] != ["wrist", "left", "right"] or h != w:
                    raise ValueError("RoboCasa requires wrist/left/right with square tiles")
                expected = (2 * h, 2 * w)
            if (image["height"], image["width"]) != expected or min(h, w) <= 0:
                raise ValueError("camera layout and canvas dimensions disagree")
        if o["text_mode"] != ("task_sidetable" if self.twp4 else "seen0_sidetable"):
            raise ValueError("Text mode differs from the dataset format")
        self.text = TextTable(
            runtime.paths["text"],
            self.inventory,
            twin=not self.twp4,
            length=config["model"]["tokenizer_max_len"],
            width=architecture["video"]["text_dim"],
            manifest=o["manifest_sha256"],
            verified=runtime.verified_text,
        )
        self.text_source = self.text.meta["source"]
        workers = t["input_pipeline"]["workers"]
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def compose(self, images):
        if self.layout == "robotwin":
            return compose_robotwin_canvas(images)
        if self.layout == "robocasa":
            return compose_robocasa_canvas(images, tile_size=self.image["camera_height"])
        return compose_multicamera_canvas(
            images,
            height=self.image["camera_height"],
            width=self.image["camera_width"],
            layout=self.layout,
        )

    def example(self, position, *, dataset=None):
        ds = self.dataset if dataset is None else dataset
        ep, start = ds.window(int(position))
        state, action, valid = self.target(ep, start)
        n = len(ep.states if self.twp4 else ep.qpos)
        context = self.text.context(ep)
        frames = start + self.offsets
        video = []
        clipped_frames = np.minimum(frames, n - 1)
        for images in ep.images_many(clipped_frames, self.cameras, ds.color_order):
            video.append(self.compose(images) * np.float32(2) - np.float32(1))
        return dict(
            pixels=np.stack(video).transpose(3, 0, 1, 2),
            action=action,
            proprio=state[None],
            action_is_pad=~valid,
            image_is_pad=frames >= n,
            context=context,
            context_mask=np.ones(self.text.context_len, bool),
            sample_weight=np.float32(1),
        )

    def validation_batch(self, positions, seed):
        return self.batch(positions, dataset=self.validation_dataset, rng_seed=seed)

    def batch(self, positions, *, step=None, dataset=None, rng_seed=None):
        ds = self.dataset if dataset is None else dataset
        m = self.config["model"]
        d = m["architecture"]["action"]["action_dim"]

        def load(pos):
            if pos >= 0:
                return self.example(pos, dataset=ds)
            return dict(
                pixels=np.zeros(
                    (3, len(self.offsets), self.image["height"], self.image["width"]), np.float32
                ),
                action=np.zeros((self.horizon, d), np.float32),
                proprio=np.zeros((1, self.state_dim), np.float32),
                action_is_pad=np.ones(self.horizon, bool),
                image_is_pad=np.ones(len(self.offsets), bool),
                **dict(
                    context=np.zeros((self.text.context_len, self.text.d_model), np.float32),
                    context_mask=np.ones(self.text.context_len, bool),
                ),
                sample_weight=np.float32(0),
            )

        examples = list(self.pool.map(load, positions)) if self.pool else list(map(load, positions))
        batch = {k: np.stack([e[k] for e in examples]) for k in examples[0]}
        batch["rng_data"] = sample_keys(
            self.seed if rng_seed is None else rng_seed, self.records(positions, ds), step=step
        )
        return batch

    def training_batch(self, step, local_slots):
        return self.batch(self.epoch_sampler.positions(step, local_slots), step=step)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)
