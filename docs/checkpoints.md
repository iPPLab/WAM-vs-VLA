# Simulation checkpoints

[Overview](../README.md) · [简体中文](checkpoints.zh-CN.md) · [Training guide](guide.md)

The [model repository](https://huggingface.co/ipplab/WAM-vs-VLA) lists ten BF16 inference checkpoints. The links below open training recipes. Use a single recipe name for each download.

| Training pool | Epochs | Final update | W-WAM | Q-VLA (M30) |
|---|---:|---:|---|---|
| `libero` | 10 | 21,700 | [libero-w-wam-standard-e10](../configs/train/libero-w-wam-standard-e10.yaml) | [libero-q-vla-m30-e10](../configs/train/libero-q-vla-m30-e10.yaml) |
| `robotwin` | 5 | 29,365 | [robotwin-w-wam-standard-e5](../configs/train/robotwin-w-wam-standard-e5.yaml) | [robotwin-q-vla-m30-e5](../configs/train/robotwin-q-vla-m30-e5.yaml) |
| `rc100` | 10 | 50,850 | [rc100-w-wam-standard-e10](../configs/train/rc100-w-wam-standard-e10.yaml) | [rc100-q-vla-m30-e10](../configs/train/rc100-q-vla-m30-e10.yaml) |
| `rc200` | 5 | 52,220 | [rc200-w-wam-standard-e5](../configs/train/rc200-w-wam-standard-e5.yaml) | [rc200-q-vla-m30-e5](../configs/train/rc200-q-vla-m30-e5.yaml) |
| `plus51` | 10 | 48,380 | [plus51-w-wam-standard-e10](../configs/train/plus51-w-wam-standard-e10.yaml) | [plus51-q-vla-m30-e10](../configs/train/plus51-q-vla-m30-e10.yaml) |

- **Original LIBERO** supplies both policies for [LIBERO](../configs/eval/libero.yaml), [Plus](../configs/eval/libero-plus.yaml) and [Pro](../configs/eval/libero-pro.yaml). Choose `plus51` for the separate expansion experiment with 17 extra demonstrations from each of three perturbation groups per task.
- **RoboTwin 2.0** uses a single checkpoint per policy for [Clean](../configs/eval/robotwin-clean.yaml) and [Randomized](../configs/eval/robotwin-randomized.yaml).
- **RoboCasa** uses [Kitchen-24](../configs/eval/robocasa.yaml) with held-out objects for both scales. The main experiment uses `rc100`. The expansion uses `rc200`. The numbers denote approximate demonstrations per task.

## What to download

Work from the repository root after [installation](guide.md). Copy the selected checkpoint into `bundles/<recipe>/`. Keep its entire `params/` tree, including hidden files. Each release includes `recipe.yaml`, `dataset.yaml`, `normalization.json`, `metadata.json` and `checksums.json`. These small files bind the training settings, action scales, step and parameter manifest together. No training trajectories or optimizer states are required for inference.

### Q-VLA

After downloading one policy, run `compare prepare-processor`. It fetches six files (about 7 MB) from a [pinned Qwen revision](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b), exports the tokenizer, processor settings and prompt template with the locked Transformers version, and checks each SHA-256. All five policies reuse the resulting `bundles/shared/qwen/` (11.4 MB) offline. If those four files are already present, the command only verifies them. No Qwen backbone or T5 download is needed.

```text
bundles/
├── shared/qwen/
│   ├── chat_template.jinja
│   ├── processor_config.json
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── libero-q-vla-m30-e10/
    ├── params/
    ├── recipe.yaml
    ├── dataset.yaml
    ├── normalization.json
    ├── metadata.json
    └── checksums.json
```

```bash
MODEL=libero-q-vla-m30-e10
hf download ipplab/WAM-vs-VLA --include "$MODEL/**" --local-dir bundles
RUN="bundles/$MODEL"
compare prepare-processor --checkpoint "$RUN"
compare verify --checkpoint "$RUN"
compare predict --checkpoint "$RUN" --protocol configs/eval/libero-plus.yaml
compare serve --checkpoint "$RUN" --protocol configs/eval/libero-plus.yaml
```

### W-WAM

The five W-WAM models share a frozen image encoder and text encoder. Download these once into an empty `weights/wan/` directory. The example uses the native BF16 [DiffSynth files](https://modelscope.cn/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors) and the [UMT5 tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) used for evaluation, about 12.8 GB together. The trained video backbone is included. Activate the model environment for the `hf` command.

```bash
mkdir -p weights/wan/text_encoder local
BASE=https://modelscope.cn/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/resolve
T5=models_t5_umt5-xxl-enc-bf16.safetensors
curl -fL --retry 3 -C - "$BASE/c535be3126c57216d921514a58251608393589b2/$T5" -o "weights/wan/text_encoder/$T5"
curl -fL --retry 3 -C - "$BASE/150f75d811d51f6c7760154aa7fec371dccda529/Wan2.2_VAE.safetensors" -o weights/wan/Wan2.2_VAE.safetensors
echo "d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23  weights/wan/text_encoder/$T5" | sha256sum -c -
echo "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996  weights/wan/Wan2.2_VAE.safetensors" | sha256sum -c -
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --revision 0fad780a534b6463e45facd96134c9f345acfa5b \
  --include 'tokenizer/*' --local-dir weights/wan
cp -n configs/paths.example.yaml local/paths.yaml
```

If you have an existing `local/paths.yaml`, check that `vae` points to the downloaded file and `umt5` to the parent of `text_encoder/` and `tokenizer/`. `verify --paths` also checks SHA-256 for the VAE, UMT5 and tokenizer. The native `Wan2.2_VAE.pth` and the five `text_encoder` shards from the tokenizer revision above are supported alternatives. Never mix encoders in one directory. For a controlled comparison, use the same file revisions and select a fixed `text_device` on the client and server.

```bash
MODEL=libero-w-wam-standard-e10
hf download ipplab/WAM-vs-VLA --include "$MODEL/**" --local-dir bundles
RUN="bundles/$MODEL"
compare verify --checkpoint "$RUN" --paths local/paths.yaml
compare predict --checkpoint "$RUN" --paths local/paths.yaml --protocol configs/eval/libero-plus.yaml
compare serve --checkpoint "$RUN" --paths local/paths.yaml --protocol configs/eval/libero-plus.yaml
```

## Check the action and run a trial

`verify` reads the complete release and checks SHA-256. Run it once after downloading. `predict` uses a deterministic synthetic observation by default. A finite `[32, 7]` output on LIBERO or RoboCasa, or `[32, 14]` on RoboTwin, checks that inference works. For a recorded observation use `--input obs.npz --output actions.npy`. The NPZ must contain the HWC RGB `canvas` assembled by the benchmark client, a 1D unnormalized `state`, and a scalar Unicode `instruction`. Preserve the client’s pixel format. LIBERO and RoboTwin use `uint8` in [0, 255]. RoboCasa uses `float32` in [0, 1]. The output is the unnormalized chunk before the simulator's gripper conversion.

Keep `serve` running. In another terminal complete the [simulator setup](../simulation/README.md) and use the same protocol file. One trial tests the full loop. For a success rate, run the complete benchmark with a fresh output path.

```bash
python simulation/evaluate.py configs/eval/libero-plus.yaml --output results/check.jsonl --limit 1
```

**Training exports.** For a step produced by `compare train`, pass `--checkpoint runs/<run>/bf16/<step> --paths local/paths.yaml` directly to `predict` or `serve`. Use the same code revision. Training exports omit the release checksum inventory. A standalone Orbax tree lacks the action statistics and recipe.
