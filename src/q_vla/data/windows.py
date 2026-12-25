import copy
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from comparison.data.windows import Windows, sample_keys

from .image_transforms import ImageTransforms
from .processing import from_processor, stack_batch
from .raw import process_record


class QVLAData(Windows):
    def __init__(self, config, runtime, model_config):
        super().__init__(config, runtime, model_config.state_dim, model_config.action_dim)
        self.c = model_config
        workers = config["training"]["workers"]
        self._pool = (
            ThreadPoolExecutor(workers, thread_name_prefix="qwen-window") if workers > 1 else None
        )
        self._thread = threading.local()
        o = self.options
        self.twp4 = o["format"] == "rpl_twp4"
        if not self.twp4 and (
            o["format"] != "robotwin_twp3" or o["action_semantics"] != "absolute_qpos"
        ):
            raise ValueError("requires robotwin_twp3/absolute_qpos or rpl_twp4 with explicit semantics")
        if o.get("text_input", "episode_instruction") != "episode_instruction":
            raise ValueError("VLA requires episode_instruction text, encoded by its own processor")
        if type(o["action_shift"]) is not int or o["action_shift"] < 0:
            raise ValueError("action_shift must be a nonnegative integer")
        if any(type(o[k]) is not int or o[k] <= 0 for k in ("cache_mib", "max_tokens", "max_patches")):
            raise ValueError("cache_mib, max_tokens and max_patches must be positive integers")
        roles = o["camera_roles"]
        if not roles or len(set(roles)) != len(roles):
            raise ValueError("select distinct camera roles explicitly")
        self.images = (
            ImageTransforms(
                o["image_preprocessing"],
                roles,
                model_config.vision,
                max_patches=o["max_patches"],
                max_tokens=o["max_tokens"],
            )
            if "image_preprocessing" in o
            else None
        )
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(runtime.paths["qwen"], local_files_only=True)
        vision = model_config.vision
        group = vision.spatial_merge_size**2
        image_count = len(self.images.output_roles) if self.images is not None else len(roles)
        patches_per_image = o["max_patches"] // image_count // group * group
        if patches_per_image < group:
            raise ValueError("max_patches is too small for selected cameras")
        max_pixels = patches_per_image * vision.patch_size**2
        processor.image_processor.size = {
            "shortest_edge": group * vision.patch_size**2,
            "longest_edge": max_pixels,
        }
        if self.images is not None and self.images.normalization == "symmetric_rgb":
            processor.image_processor.image_mean = [0.5] * 3
            processor.image_processor.image_std = [0.5] * 3
            processor.image_processor.do_normalize = True
        self.processor = processor

    def example(self, position, *, train=False, seed=0, step=0, sample_index=0, dataset=None):
        dataset = self.dataset if dataset is None else dataset
        ep, start = dataset.window(position)
        state, actions, valid = self.target(ep, start)
        images = ep.images(start, self.cameras, dataset.color_order)
        images = [Image.fromarray(x) if isinstance(x, np.ndarray) else x for x in images]
        if self.images is not None:
            images = self.images(
                images, train=train, seed=seed, step=step, position=position, sample_index=sample_index
            )
        if self._pool is not None and (not hasattr(self._thread, "processor")):
            self._thread.processor = copy.deepcopy(self.processor)
        processed = process_record(
            self._thread.processor if self._pool is not None else self.processor,
            {"prompt": ep.prompts[0]},
            ".",
            decoded_images=images,
            camera_roles=self.images.output_roles if self.images is not None else None,
            resize_images=self.images is None,
            rescale_images=self.images.rescale_images if self.images is not None else None,
        )
        if self.images is not None:
            self.images.validate_processed(processed, self.c.vision)
        o = self.options
        example = from_processor(
            processed,
            state,
            self.c,
            o["max_tokens"],
            o["max_patches"],
        )
        example["actions"] = actions
        example["action_mask"] = valid
        return example

    def batch(self, step, global_batch_size, seed, *, micro_batch_size=None, micro_index=0):

        size = micro_batch_size or global_batch_size
        if global_batch_size % size or not 0 <= micro_index < global_batch_size // size:
            raise ValueError("invalid microbatch selection")
        slots = self.runtime.batch_positions(size) + micro_index * size
        indices = self.epoch_sampler.positions(step, slots)

        def example(pair):
            i, slot = pair
            if i < 0:
                return self.padding_example()
            return self.example(int(i), train=True, seed=seed, step=step, sample_index=int(slot))

        pairs = zip(indices, slots, strict=True)
        return stack_batch(list(self._pool.map(example, pairs) if self._pool else map(example, pairs)))

    def validation_batch(self, positions, seed):
        ds = self.validation_dataset

        def example(position):
            if position < 0:
                return self.padding_example()
            return self.example(int(position), train=False, dataset=ds)

        batch = stack_batch(
            list(self._pool.map(example, positions) if self._pool else map(example, positions))
        )
        batch["rng_data"] = sample_keys(seed, self.records(positions, ds))
        return batch

    def padding_example(self):
        processed = {"input_ids": np.array([[0]], np.int32)}
        out = from_processor(
            processed,
            np.zeros(self.c.state_dim, np.float32),
            self.c,
            self.options["max_tokens"],
            self.options["max_patches"],
        )
        out["actions"] = np.zeros((self.c.action_horizon, self.c.action_dim), np.float32)
        out["action_mask"] = np.zeros(self.c.action_horizon, bool)
        return out

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
