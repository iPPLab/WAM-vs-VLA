"""BF16 UMT5-XXL with native Wan and Transformers checkpoints."""

import fcntl
import hashlib
import html
import json
import math
import tempfile
from functools import lru_cache
from pathlib import Path

import ftfy
import numpy as np
import torch
import transformers
from safetensors import safe_open
from torch.nn import functional as F
from transformers import AutoTokenizer

from comparison.bundle import sha256

from .data.text import DEFAULT_PROMPT, format_prompt


def relative_buckets(n, device):
    pos = torch.arange(n, device=device)
    offset = pos[None, :] - pos[:, None]
    distance = offset.abs()
    far = 8 + (torch.log(distance.float().clamp(min=8) / 8) / math.log(128 / 8) * 8).long()
    return (offset > 0).long() * 16 + torch.where(distance < 8, distance, far.clamp(max=15))


def norm(x, scale):
    y = x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    return scale * y.to(scale.dtype)


def encode(weights, ids, mask, layers=24, heads=64):
    x = F.embedding(ids, weights["shared.weight"])
    b, n, d = x.shape
    buckets = relative_buckets(n, ids.device)
    for i in range(layers):
        prefix = f"encoder.block.{i}.layer."
        a = prefix + "0.SelfAttention."
        y = norm(x, weights[prefix + "0.layer_norm.weight"])
        q, k, v = (F.linear(y, weights[a + p + ".weight"]).view(b, n, heads, -1) for p in "qkv")
        bias = F.embedding(buckets, weights[a + "relative_attention_bias.weight"]).permute(2, 0, 1)[
            None
        ]
        bias = bias.expand(b, -1, -1, -1).masked_fill(~mask[:, None, None, :], torch.finfo(y.dtype).min)
        logits = torch.einsum("binc,bjnc->bnij", q, k) + bias
        probs = F.softmax(logits.float(), dim=-1).to(y.dtype)
        h = torch.einsum("bnij,bjnc->binc", probs, v).reshape(b, n, d)
        x = x + F.linear(h, weights[a + "o.weight"])
        y = norm(x, weights[prefix + "1.layer_norm.weight"])
        ff = prefix + "1.DenseReluDense."
        z = F.linear(y, weights[ff + "wi_0.weight"])
        gate = 0.5 * z * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z.pow(3.0))))
        x = x + F.linear(F.linear(y, weights[ff + "wi_1.weight"]) * gate, weights[ff + "wo.weight"])
    return norm(x, weights["encoder.final_layer_norm.weight"]).masked_fill(~mask[..., None], 0)


def resolve_device(device):
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("UMT5 device must be auto, cpu or cuda")
    if device == "cpu":
        return "cpu"
    supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    if supported:
        return "cuda"
    if device == "cuda":
        raise RuntimeError("UMT5 needs BF16 CUDA PyTorch. See docs/guide.md or choose cpu.")
    return "cpu"


def encoder_versions():
    return dict(
        implementation="wan-umt5-bf16-v1",
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        ftfy=ftfy.__version__,
    )


def text_source(root):
    def files(name, pattern):
        paths = sorted(p for p in (root / name).glob(pattern) if p.is_file())
        if not paths:
            raise FileNotFoundError(f"Missing {name}/{pattern} under {root}")
        return {p.name: sha256(p) for p in paths}

    return dict(
        **encoder_versions(),
        weights=files("text_encoder", "*.safetensors"),
        tokenizer=files("tokenizer", "*"),
    )


def check_source(root, expected):
    if not expected.get("weights") or not expected.get("tokenizer"):
        raise ValueError("Missing UMT5 weight or tokenizer fingerprints")
    actual = text_source(root) if root is not None else encoder_versions()
    for field, value in actual.items():
        recorded = expected.get(field)
        if field == "torch":
            # A table built with the CPU wheel can be read by the matching CUDA build.
            value, recorded = value.split("+")[0], str(recorded).split("+")[0]
        if recorded != value:
            raise ValueError(f"UMT5 cache mismatch: {field}")


def encoder_key(name):
    """Translate Wan's original UMT5 names into the Transformers encoder layout."""
    if name == "token_embedding.weight":
        return "shared.weight"
    if name == "norm.weight":
        return "encoder.final_layer_norm.weight"
    if not name.startswith("blocks."):
        return name
    _, i, suffix = name.split(".", 2)
    sublayer = {
        "norm1.weight": "0.layer_norm.weight",
        "norm2.weight": "1.layer_norm.weight",
        "pos_embedding.embedding.weight": "0.SelfAttention.relative_attention_bias.weight",
        "ffn.gate.0.weight": "1.DenseReluDense.wi_0.weight",
        "ffn.fc1.weight": "1.DenseReluDense.wi_1.weight",
        "ffn.fc2.weight": "1.DenseReluDense.wo.weight",
    }.get(suffix, suffix.replace("attn.", "0.SelfAttention."))
    return f"encoder.block.{i}.layer.{sublayer}"


class TextEncoder:
    def __init__(self, root, length=128, device="auto", cache_mode="disabled"):
        device = resolve_device(device)
        if cache_mode not in ("disabled", "per_prompt"):
            raise ValueError("text_cache must be disabled or per_prompt")
        self.encode_instruction = (
            lru_cache(maxsize=128)(self._encode) if cache_mode == "per_prompt" else self._encode
        )
        if device == "cuda":
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        self.device = device
        self.length = length
        directory = root / "text_encoder"
        self.weights = {}
        for shard in sorted(directory.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as f:
                for key in f.keys():
                    name = encoder_key(key)
                    if name.startswith(("shared.", "encoder.block.", "encoder.final_layer_norm.")):
                        if name in self.weights:
                            raise ValueError(
                                f"Duplicate UMT5 tensor {name}. Use a single encoder snapshot."
                            )
                        self.weights[name] = f.get_tensor(key).to(device, torch.bfloat16)
        block_keys = (
            "0.layer_norm",
            "0.SelfAttention.q",
            "0.SelfAttention.k",
            "0.SelfAttention.v",
            "0.SelfAttention.o",
            "0.SelfAttention.relative_attention_bias",
            "1.layer_norm",
            "1.DenseReluDense.wi_0",
            "1.DenseReluDense.wi_1",
            "1.DenseReluDense.wo",
        )
        expected = {"shared.weight", "encoder.final_layer_norm.weight"}
        expected.update(
            f"encoder.block.{i}.layer.{name}.weight" for i in range(24) for name in block_keys
        )
        if missing := expected.difference(self.weights):
            raise ValueError(f"Missing Wan UMT5-XXL tensors: {sorted(missing)}")

    def __call__(self, instruction):
        return self.encode_instruction(instruction)

    @torch.inference_mode()
    def _encode(self, instruction):
        prompt = html.unescape(html.unescape(ftfy.fix_text(format_prompt(instruction))))
        inputs = self.tokenizer(
            [" ".join(prompt.split())],
            max_length=self.length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        mask = inputs.attention_mask.bool()
        context = encode(self.weights, inputs.input_ids, mask)
        return context.cpu(), mask.cpu()


def cache(assets, device, length=128):
    """Deduplicate the training prompts in the prepared manifest."""
    twin = (assets.paths["training_data"] / "MANIFEST.json").is_file()
    name = "MANIFEST.json" if twin else "manifest.jsonl"
    target = assets.paths["text"]
    manifest_hash = sha256(assets.paths["training_data"] / name)
    root = assets.paths.get("umt5")

    def reuse():
        from .data.text import verify_table

        meta = verify_table(target)
        if meta["manifest_sha256"] != manifest_hash or meta["max_len"] != length:
            raise ValueError("Text cache belongs to a different manifest or sequence length")
        check_source(root, meta["source"])
        assets.verified_text = meta
        print(f"Reusing {meta['n_rows']} verified UMT5 rows in {target}", flush=True)

    if target.exists():
        return reuse()
    with (target.parent / ".text.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            return reuse()
        if root is None:
            raise ValueError("Set umt5 in paths.yaml to create the training text cache")
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".text-") as tmp:
            output = Path(tmp) / "text"
            _write(assets, resolve_device(device), length, output, name, twin, manifest_hash)
            output.rename(target)
        print(f"Created UMT5 cache in {target}", flush=True)


def _write(assets, device, length, target, name, twin, manifest_hash):
    with assets.open_asset("training_data", name) as f:
        records = json.load(f)["episodes"] if twin else [json.loads(line) for line in f if line.strip()]
    instructions = sorted({item["instruction"] for item in records})
    source = text_source(assets.paths["umt5"])
    encoder = TextEncoder(assets.paths["umt5"], length=length, device=device)
    target.mkdir(exist_ok=False)
    checksums = {}

    def write(name, content):
        if not isinstance(content, bytes):
            content = json.dumps(content, ensure_ascii=False).encode()
        (target / name).write_bytes(content)
        checksums[name] = hashlib.sha256(content).hexdigest()

    with (target / "emb.f16").open("wb") as ef, (target / "mask.u8").open("wb") as mf:
        eh, mh = hashlib.sha256(), hashlib.sha256()
        for prompt in instructions:
            row, mask = encoder(prompt)
            for f, h, t in [(ef, eh, row.half()), (mf, mh, mask.byte())]:
                if not torch.isfinite(t).all():
                    raise ValueError("Nonfinite UMT5 cache row")
                blob = t.numpy().tobytes()
                h.update(blob)
                f.write(blob)
    checksums.update({"emb.f16": eh.hexdigest(), "mask.u8": mh.hexdigest()})
    if twin:
        row_index = {text: i for i, text in enumerate(instructions)}
        rows = np.full(max(entry["episode_id"] for entry in records) + 1, -1, dtype="<i4")
        for item in records:
            rows[item["episode_id"]] = row_index[item["instruction"]]
        write("rows.i32", rows.tobytes())
    else:
        write("task_to_row.json", {})
    write("texts.json", [format_prompt(x) for x in instructions])
    write(
        "meta.json",
        dict(
            source=source,
            manifest_sha256=manifest_hash,
            device=device,
            dtype="float16",
            max_len=length,
            d_model=4096,
            n_rows=len(instructions),
            template=DEFAULT_PROMPT,
            granularity="seen0" if twin else "instruction",
            lookup_mode="exact_prompt",
            emb_sha256=eh.hexdigest(),
            mask_sha256=mh.hexdigest(),
            encoder="umt5-xxl-bf16",
        ),
    )
    write("checksums.json", checksums)
