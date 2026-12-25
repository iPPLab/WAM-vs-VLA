import hashlib
import json
import math

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


class ImageTransforms:
    def __init__(self, options, roles, vision, *, max_patches, max_tokens):
        self.options, self.roles = (options, tuple(roles))
        expected = {"height", "width", "max_non_image_tokens", "augmentation"}
        if not expected <= set(options) or set(options) - expected - {
            "resize_mode",
            "layout",
            "camera_height",
            "camera_width",
            "resize_backend",
            "normalization",
        }:
            raise ValueError(
                f"image_preprocessing requires {sorted(expected)} and optional resize_mode/layout"
            )
        self.layout = options.get("layout", "separate")
        self.resize_backend = options.get("resize_backend", "torch_float32")
        if self.resize_backend not in ("torch_float32", "bilinear_aa"):
            raise ValueError("unknown resize_backend")
        if self.resize_backend == "bilinear_aa" and self.layout not in (
            "horizontal",
            "vertical",
            "robocasa",
        ):
            raise ValueError(
                "bilinear_aa resize_backend requires a horizontal, vertical or robocasa canvas"
            )
        self.normalization = options.get("normalization", "processor")
        if self.normalization not in ("processor", "symmetric_rgb"):
            raise ValueError("normalization must be processor or symmetric_rgb")
        if self.layout not in ("separate", "robotwin_canvas", "horizontal", "vertical", "robocasa"):
            raise ValueError(
                "layout must be separate, robotwin_canvas, horizontal, vertical or robocasa"
            )
        self.output_roles = list(self.roles)
        self.rescale_images = None
        if self.layout == "robotwin_canvas":
            if self.roles != ("head", "left_wrist", "right_wrist"):
                raise ValueError(
                    "robotwin_canvas requires head, left_wrist, right_wrist in that order"
                )
            self.output_roles = [
                "robotwin_canvas (top: head; bottom-left: left_wrist; bottom-right: right_wrist)"
            ]
            self.rescale_images = False
        if self.layout in ("horizontal", "vertical"):
            if not self.roles:
                raise ValueError("camera canvas requires at least one camera")
            self.output_roles = [f"{self.layout}_canvas ({', '.join(self.roles)})"]
            self.rescale_images = False
        if self.layout == "robocasa":
            if self.roles != ("wrist", "left", "right"):
                raise ValueError("robocasa requires wrist, left, right in that order")
            if self.resize_backend != "bilinear_aa":
                raise ValueError("robocasa requires the bilinear_aa float resize backend")
            self.output_roles = ["robocasa_canvas (top: wrist; bottom-left: left; bottom-right: right)"]
            self.rescale_images = False
        self.resize_mode = options.get("resize_mode", "pad_bicubic")
        if self.resize_mode not in ("pad_bicubic", "resize_bilinear", "float_bilinear_antialias"):
            raise ValueError("unsupported resize_mode")
        self.height, self.width = (options["height"], options["width"])
        if self.layout in ("horizontal", "vertical", "robocasa"):
            self.camera_height, self.camera_width = (options["camera_height"], options["camera_width"])
            if any(type(v) is not int or v <= 0 for v in (self.camera_height, self.camera_width)):
                raise ValueError("camera dimensions must be positive integers")
            canvas = (
                (self.camera_height, len(roles) * self.camera_width)
                if self.layout == "horizontal"
                else (len(roles) * self.camera_height, self.camera_width)
            )
            if self.layout == "robocasa":
                if self.camera_height != self.camera_width:
                    raise ValueError("robocasa requires square base tiles")
                canvas = (2 * self.camera_height, 2 * self.camera_width)
            if (self.height, self.width) != canvas or self.resize_mode != "float_bilinear_antialias":
                raise ValueError(
                    "camera canvas requires matching tile dimensions and float_bilinear_antialias"
                )
        elif self.resize_mode == "float_bilinear_antialias":
            raise ValueError("float_bilinear_antialias requires a horizontal or vertical canvas")
        elif {"camera_height", "camera_width"} & set(options):
            raise ValueError("camera dimensions require a horizontal or vertical canvas")
        if self.layout == "robotwin_canvas" and (
            (self.height, self.width) != (384, 320) or self.resize_mode != "resize_bilinear"
        ):
            raise ValueError(
                "robotwin_canvas requires height=384, width=320, resize_mode=resize_bilinear"
            )
        self.max_non_image_tokens = options["max_non_image_tokens"]
        factor = vision.patch_size * vision.spatial_merge_size
        if any(
            type(v) is not int or v <= 0 for v in (self.height, self.width, self.max_non_image_tokens)
        ):
            raise ValueError("image dimensions and non-image token budget must be positive integers")
        if self.height % factor or self.width % factor:
            raise ValueError(f"image dimensions must be divisible by {factor}")
        self.patches = len(self.output_roles) * self.height * self.width // vision.patch_size**2
        self.tokens = self.patches // vision.spatial_merge_size**2
        if self.patches > max_patches or self.tokens + self.max_non_image_tokens > max_tokens:
            raise ValueError("fixed image/token budgets exceed max_patches or max_tokens")
        self.augmentation = options["augmentation"]
        a = self.augmentation
        expected = {
            "enabled",
            "geometry_roles",
            "crop_fraction",
            "rotation_degrees",
            "brightness",
            "contrast",
            "saturation",
        }
        if set(a) != expected or type(a["enabled"]) is not bool:
            raise ValueError("invalid image augmentation configuration")
        if self.layout != "separate" and a["enabled"]:
            raise ValueError("camera canvases require augmentation.enabled=false")
        if not isinstance(a["geometry_roles"], list) or not set(a["geometry_roles"]) <= set(roles):
            raise ValueError("geometry_roles must select configured camera roles")
        for name in ("crop_fraction", "rotation_degrees", "brightness", "contrast", "saturation"):
            if type(a[name]) not in (float, int) or not math.isfinite(a[name]):
                raise ValueError(f"invalid augmentation {name}")
        if not 0 < a["crop_fraction"] <= 1 or not 0 <= a["rotation_degrees"] <= 5:
            raise ValueError("crop_fraction must be in (0, 1]; rotation_degrees must be in [0, 5]")
        if any(not 0 <= a[k] <= 1 for k in ("brightness", "contrast", "saturation")):
            raise ValueError("color jitter strengths must be in [0, 1]")

    def __call__(self, images, *, train=False, seed=0, step=0, position=0, sample_index=0):
        if len(images) != len(self.roles):
            raise ValueError("image count differs from configured camera roles")
        if self.layout == "robotwin_canvas":
            from comparison.data.canvas import compose_robotwin_canvas

            return [compose_robotwin_canvas(images)]
        if self.layout == "robocasa":
            from comparison.data.canvas import compose_robocasa_canvas

            return [compose_robocasa_canvas(images, tile_size=self.camera_height)]
        if self.layout in ("horizontal", "vertical"):
            from comparison.data.canvas import _resize

            if self.resize_backend == "bilinear_aa":
                from .resize import resize_bilinear_aa

                tiles = [
                    resize_bilinear_aa(
                        np.multiply(
                            np.asarray(image.convert("RGB")), np.float32(1.0 / 255.0), dtype=np.float32
                        ),
                        self.camera_height,
                        self.camera_width,
                    )
                    for image in images
                ]
            else:
                tiles = [
                    _resize(
                        np.asarray(image.convert("RGB"), np.float32) / np.float32(255),
                        self.camera_height,
                        self.camera_width,
                    )
                    for image in images
                ]
            return [np.concatenate(tiles, axis=1 if self.layout == "horizontal" else 0)]
        output = []
        a = self.augmentation
        for image, role in zip(images, self.roles, strict=True):
            if self.resize_mode == "resize_bilinear":
                image = image.convert("RGB").resize(
                    (self.width, self.height), Image.Resampling.BILINEAR
                )
            else:
                image = ImageOps.pad(
                    image.convert("RGB"),
                    (self.width, self.height),
                    method=Image.Resampling.BICUBIC,
                    color=(127, 127, 127),
                )
            if train and a["enabled"]:
                key = json.dumps(
                    [int(seed), int(step), int(position), int(sample_index), role]
                ).encode()
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "little"))
                if role in a["geometry_roles"]:
                    w = max(1, int(self.width * a["crop_fraction"]))
                    h = max(1, int(self.height * a["crop_fraction"]))
                    x = int(rng.integers(self.width - w + 1))
                    y = int(rng.integers(self.height - h + 1))
                    image = image.crop((x, y, x + w, y + h)).resize(
                        (self.width, self.height), Image.Resampling.BICUBIC
                    )
                    image = image.rotate(
                        rng.uniform(-a["rotation_degrees"], a["rotation_degrees"]),
                        resample=Image.Resampling.BICUBIC,
                        fillcolor=(127, 127, 127),
                    )
                operations = [
                    (ImageEnhance.Brightness, "brightness"),
                    (ImageEnhance.Contrast, "contrast"),
                    (ImageEnhance.Color, "saturation"),
                ]
                for i in rng.permutation(len(operations)):
                    op, name = operations[i]
                    image = op(image).enhance(rng.uniform(1 - a[name], 1 + a[name]))
            output.append(image)
        return output

    def validate_processed(self, processed, vision):
        grids = np.asarray(processed["image_grid_thw"])
        expected = np.tile(
            [1, self.height // vision.patch_size, self.width // vision.patch_size],
            (len(self.output_roles), 1),
        )
        if not np.array_equal(grids, expected):
            raise ValueError("processor changed the fixed image grid")
        if len(processed["pixel_values"]) != self.patches:
            raise ValueError("processor patch count differs from fixed image budget")
        non_image = processed["input_ids"].shape[1] - self.tokens
        if non_image > self.max_non_image_tokens:
            raise ValueError(
                f"Non-image tokens {non_image} exceed budget {self.max_non_image_tokens}; no truncation"
            )
