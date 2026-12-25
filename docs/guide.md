# Training and evaluation guide

[Overview](../README.md) · [简体中文](guide.zh-CN.md)

Run commands from the repository root. For inference with a compatible checkpoint, follow section 1, read the [checkpoint guide](checkpoints.md), then skip to section 6.

In the training recipes, `family: w-wam` selects W-WAM and `family: q-vla` selects Q-VLA.

The example below starts with original LIBERO. If you already have aligned trajectories, go straight to preparation. If you have the raw downloads, first convert them to the episode format in section 3. The final sections describe architecture changes, ablations and checks for paired experiments.

### Repository map

| Directory | Start here |
| --- | --- |
| [src/comparison](../src/comparison/) | [CLI](../src/comparison/cli.py), [configuration](../src/comparison/config.py), [data windows](../src/comparison/data/windows.py), [action block](../src/comparison/action.py), [training](../src/comparison/runtime.py), [validation](../src/comparison/validation.py) and [policy service](../src/comparison/serve.py) |
| [src/w_wam](../src/w_wam/) | Wan video and action paths, VAE, UMT5, [flow losses](../src/w_wam/objective.py) and [sampling](../src/w_wam/inference.py) |
| [src/q_vla](../src/q_vla/) | Vision and text processing, [prefix and action paths](../src/q_vla/model/model.py), [sampling](../src/q_vla/inference.py) |
| [configs](../configs/) and [simulation](../simulation/) | Paper recipes, evaluation protocols, simulator versions and clients |

## 1. Install and choose an experiment

The model environment targets Linux x86-64 and Python 3.12. Install [uv](https://docs.astral.sh/uv/), open the repository root and choose one `uv sync` command for your hardware. [pyproject.toml](../pyproject.toml) and [uv.lock](../uv.lock) pin JAX 0.11.0, Flax 0.12.8, Optax 0.2.8, PyTorch 2.14.0 and Transformers 5.14.1. Install simulators separately in section 6.

```bash
uv sync --frozen                 # CPU
# uv sync --frozen --extra cuda  # JAX CUDA 12, PyTorch CPU
# uv sync --frozen --no-default-groups --extra cuda13  # JAX + PyTorch CUDA 13
# uv sync --frozen --extra tpu   # JAX on TPU
source .venv/bin/activate
compare list
compare init libero-w-wam-standard-e10 local
compare show local/train.yaml --dataset-config local/data.yaml
```

`compare list` prints 46 recipes. Use a new directory for `init`. The commands read `configs/` from the repository root. Inspecting a recipe requires no weights.

| File | Purpose |
| --- | --- |
| [configs/training.yaml](../configs/training.yaml) | Defaults for training, optimization, validation and each policy family. A change affects recipes that inherit the field. |
| [configs/train/](../configs/train/) → `local/train.yaml` | One run. `init` expands `train` and `policy`. Use `expert`, `model` and `validation` for individual overrides. |
| [configs/expert.yaml](../configs/expert.yaml) | Action expert dimensions and initialization shared by the two families. |
| [w-wam.yaml](../configs/w-wam.yaml) / [q-vla.yaml](../configs/q-vla.yaml) | Backbone structure, time schedule or positional encoding for each family. |
| [configs/data/](../configs/data/) → `local/data.yaml` | Tasks, cameras, state and action semantics, augmentation sampling, split and normalization before packing. |
| [paths.example.yaml](../configs/paths.example.yaml) → `local/paths.yaml` | Local data, weight and output locations. Relative paths start at the directory containing this file. |
| [configs/eval/](../configs/eval/) | Simulation protocols. Select the training pool and evaluation environment separately. |

`compare show` reads the repository data template by default. Pass `--dataset-config` to inspect a custom template or the schedule for a prepared snapshot.

## 2. Prepare model files

Edit `local/paths.yaml`. Download the files for the family you plan to run. The example paths below are relative to the repository root with the default template.

| Key | Source | Location |
| --- | --- | --- |
| `wan` | Native [Wan2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) video safetensors shards only | `weights/wan/video/` |
| `vae` | [Wan VAE](checkpoints.md) | `weights/wan/Wan2.2_VAE.safetensors` |
| `umt5` | Same as [evaluation](checkpoints.md) `tokenizer/` + `text_encoder/` | `weights/wan/` |
| `qwen` | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) shards, config, tokenizer and processor | `weights/qwen/` |
| `data_root` / `output` | Prepared snapshots / run outputs | `assets/data/` / `runs/` |

W-WAM uses the first three entries. Q-VLA uses `qwen`. Keep the original filenames. Use local files or mounted directories. For multi-host jobs, make the same input snapshot available on every host and share the output directory.

Use seekable local files, including mounted paths. URI schemes such as `gs://`, `s3://` and HTTP are unsupported. Training Q-VLA requires the full Qwen3-VL-8B-Instruct snapshot including the processor's `chat_template.json` or `chat_template.jinja`. For inference, [`compare prepare-processor`](checkpoints.md#q-vla) fetches and verifies just the processor.

## 3. Data sources and inputs

| Training pool | Source and selection | Camera keys | State → action |
| --- | --- | --- | --- |
| LIBERO | [LIBERO-fastwam](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91), 1,712 episodes across 40 Spatial, Object, Goal and Long tasks | `main, wrist` | 8 → 7, end-effector deltas |
| LIBERO-Plus augmentation | [Plus LeRobot](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot/tree/22c57433fef692b5b9ecc0795344daac7fa867a5), equal quotas per task across three categories | `main, wrist` | 8 → 7, end-effector deltas |
| RoboCasa Kitchen-24 | 1,199 [Cosmos Policy human demonstrations](https://huggingface.co/datasets/nvidia/RoboCasa-Cosmos-Policy/tree/ac2507f51f0ea090fd10f7780947f6941dbbf1c7) with optional additions from 7,200 [MimicGen trajectories](https://huggingface.co/datasets/kimtaey/robocasa_mg_gr00t_300/tree/031d34da057fd2e8ab8b5034491c6311fa09c7ce) | `wrist, left, right` | 9 → 7, end-effector deltas |
| RoboTwin 2.0 | 50 tasks, 2,500 Clean and 25,000 Randomized episodes. The [public LeRobot release](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam/tree/aac262c35d02cc71b2f6ef670bd65fd9f2bb2547) is a source for preparing inputs. The experiments read TWP3. | `head, left_wrist, right_wrist` | 14 → 14, next absolute joint positions |
| Franka | Four real-robot tasks. Supply your own demonstrations. | `main, wrist` | 8 → 8, absolute joint commands and binary gripper |

**Conversions before mixing**

- Original LIBERO uses `observation.images.image` and `observation.images.wrist_image`. Plus uses `observation.images.front` and `observation.images.wrist`. Preserve native resolution and orientation during packing. The reader resizes each tile to 224×224 and joins the two into a 224×448 canvas. Convert the Plus gripper with `(1 - g) / 2` to the original convention of 0 closed and 1 open.
- Join the [community category table](https://huggingface.co/datasets/katsukiono/libero-plus-episode-categories/tree/64d4c3244865528f8842e4a2ccc3e7a12fc51530) in `episode_categories.csv` to the 14,347 Plus candidates by `episode_index`. Cross-check suite, task text and length for each episode. Keep the source label `env`. It does not identify pure background and pure layout changes separately.
- RoboCasa human demonstrations use `robot_states` and `actions[:, :7]`. For generated demonstrations take zero-based columns `[21,22,7,8,9,13,14,15,16]` from the 53-dimensional state, slice actions with `[:, 5:12]` and map the gripper with `2*g - 1`. Align video to command timestamps and omit trailing frames without commands. The deployment canvas has a 176×352 wrist strip above two 176×176 side views, in height × width order.

### Representing an episode

`compare prepare` takes a **JSONL index and one NPZ per episode**. Decode images or video from the source, recover the episode instruction and synchronize cameras, states and commands first. The repository starts at this packing interface. Source-specific converters from raw LeRobot directories, archives or HDF5 files to NPZ are outside this release.

Here is one line of `inputs/libero.jsonl`. Read the actual instruction, identifiers and arrays from the same demonstration.

```json
{"id":"fastwam-ee018b997c43-twp4-jpeg-q95-444-v1:goal:000000","suite":"goal","task":"goal/00","episode_index":0,"instruction":"open the middle drawer of the cabinet","npz":"goal/episode_000000.npz"}
```

The ID prefix records the source dataset version. Keep the original episode IDs for reproducible sampling across both policies.

`npz` is relative to the index directory. Keep each camera as a separate RGB `uint8[T,H,W,3]` array. The packer writes JPEG at quality 95 with 4:4:4 sampling. The example assumes the upstream decoder has produced aligned arrays.

```python
from pathlib import Path
import numpy as np

path = Path("inputs/goal/episode_000000.npz")
path.parent.mkdir(parents=True, exist_ok=True)
np.savez(path, main=main, wrist=wrist, state=state.astype("float32"),
         action=action.astype("float32"), timestamp=timestamp.astype("float64"))
```

- **LIBERO, RoboCasa and Franka** use TWP4. Each row aligns `state[T,S]`, `action[T,A]` and `timestamp[T]` in seconds. Keep observations with corresponding actions. LIBERO state concatenates end-effector position, axis-angle rotation and two finger positions. RoboCasa uses both finger positions, end-effector position and an XYZW quaternion.
- **RoboTwin** uses TWP3. Supply the three cameras and `qpos[T,14]` for `T−1` windows. Use an integer `id` and the episode's first training instruction `seen[0]`. Keep test instructions separate.
- **Custom data** can use the same interface. Edit `state_dim`, `action_dim`, `camera_roles`, `padding_action_zero_dims` and both image sections in `local/data.yaml`. `tasks: null` selects all tasks. A list restricts the pool to those task keys. Match camera order, gripper and coordinate conventions at deployment. New action semantics or simulators need corresponding reader or deployment code. See the [data contract](data.md).

## 4. Pack, select and cache text

### Original LIBERO

Use a fresh `data_root/libero/` directory. The two policies can share this snapshot. For Q-VLA alone, skip `cache-text` and the W-WAM check.

```bash
compare prepare local/train.yaml --paths local/paths.yaml --dataset-config local/data.yaml \
  --index inputs/libero.jsonl
DATA=assets/data/libero/dataset.yaml
compare show local/train.yaml --dataset-config "$DATA"
compare cache-text local/train.yaml --paths local/paths.yaml  # optional precomputation
compare check local/train.yaml --paths local/paths.yaml
compare check libero-q-vla-m30-e10 --paths local/paths.yaml
```

`prepare` writes `training_data/`, `normalization.json`, `epoch_orders.json` and **`dataset.yaml`** with actual window counts and checksums. Once prepared, `cache-text`, `check` and `train` default to this file under `data_root/<dataset>/`. `check` verifies the split, epoch orders and validation panel size and decodes one training window without loading the full backbone.

After changing global batch, epochs, seed, episodes or split, rerun `prepare` in a new data directory. The saved `epoch_orders.json` belongs to that training schedule.

For an existing **unmixed TWP4** dataset, replace `--index inputs/libero.jsonl` in the preparation command with `--twp inputs/libero`. The directory must contain `spec.json`, `tasks.json`, `manifest.jsonl` and the referenced trajectories. Preparation links `training_data` to this directory and recomputes statistics and epoch orders without recompressing images. Keep the source available throughout training. Use the two-index workflow below to select augmentations.

**W-WAM text.** The first `check` or `train` builds `text/` for the unique instructions in the manifest. To precompute it, use `compare cache-text local/train.yaml --paths local/paths.yaml --device cuda`. Encoding uses BF16. The training format stores FP16 rows and memory-maps both embeddings and masks. Checks cover the manifest, prompt template, row mapping, encoder and tokenizer hashes, library versions and table contents. Move an unversioned or incompatible table aside before rebuilding it.

`--device auto` selects native BF16 CUDA when PyTorch supports it and CPU otherwise. Pin `cpu` or `cuda` to control generation. A verified existing cache is reused. Before multi-host training, precompute once and distribute the same snapshot. If training hosts have the verified table but no UMT5 weights, omit `umt5` from the training paths file. In that case only the recorded identity and cache files can be checked. Evaluation still requires UMT5. Every replan encodes the instruction by default. Use `text_cache: per_prompt` for process-local reuse or `disabled` for timing. Q-VLA does not read UMT5.

For a numerical comparison, reuse the same prepared snapshot, including the complete `text/` directory, on every host and in both runs. Keep the original instruction strings and masks. BF16 encoders can produce different values with different devices, library versions or batch sizes. If you regenerate the cache, record those settings and compare the embeddings before attributing a loss change to a model edit.

### Add demonstrations

Supply two indices. The base index holds the original demonstrations and the extra index holds the candidate pool. Plus also requires a `category` field. Use the same task keys across indices. Each example creates a separate snapshot.

```bash
compare prepare plus24-w-wam-standard-e14 --paths local/paths.yaml \
  --index inputs/libero.jsonl --extra-index inputs/plus.jsonl
compare prepare rc100-w-wam-standard-e10 --paths local/paths.yaml \
  --index inputs/human.jsonl --extra-index inputs/mimicgen.jsonl
```

Selection, splitting and shuffling use independent seeds. See [selection](../src/comparison/data/selection.py), [episode splitting](../src/comparison/data/episode_split.py) and [epoch sampling](../src/comparison/data/epoch_sampling.py).

1. **Select episodes.** Rank each group by a SHA-256 digest of `mix.seed`, a namespace, task key, optional category and stable episode ID. Take the first `quota` candidates. For Plus, select 4 / 8 / 17 per task from each of `env`, `camera_pose` and `sensor_noise`, giving +12 / +24 / +51. `env` is the upstream label. For RoboCasa, add 0 / 50 / 150 / 200 generated episodes per task. With fixed candidates, IDs and seed, smaller pools are subsets of larger ones before splitting. No published ID lists are required.
2. **Hold out complete episodes.** `episode_split.seed` controls the split. Share one snapshot between policies. Each pool size gets its own split, so validation episodes can change with pool size.
3. **Visit windows.** Each epoch uses a global permutation seeded by `train.seed + epoch`, starting at epoch zero. Hosts and microbatches take disjoint slots of each batch. Each valid window appears once per full epoch. Padding in the final batch contributes zero weight. Longer episodes contribute more windows.

Prepare a new snapshot when changing seeds, changing the global batch or extending the schedule. For a 10 vs 14 epoch comparison, prepare 14 epochs and reuse the first 10 with the same seed and batch size. Compare `split.json`, the manifest and normalization digests and the hashes of shared epochs between paired runs.

## 5. Train and validate

Run either training command independently. Give every run a fresh output name.

```bash
compare train local/train.yaml --paths local/paths.yaml --run w-wam
compare train libero-q-vla-m30-e10 --paths local/paths.yaml --run q-vla
```

For one host, run directly. For multiple hosts, launch the same command with `--distributed` on each process using a JAX-supported launcher. Both `global_batch` and `micro_batch` span the full mesh. The microbatch must divide the global batch and be divisible by the total number of devices. `128 / 32 = 4` means four microbatches per update. Validation has a separate `batch_size`.

To compare the first 20 updates with a previous run, use a fresh run name and `--stop-after 20`. Prepare identical inputs on each host or mount a snapshot prepared once on shared storage. Run the following on every process. Omit `--distributed` for one host.

```bash
compare train local/train.yaml --paths local/paths.yaml --run w-wam-check --distributed --stop-after 20
```

The launcher can use JAX auto-discovery or set three variables explicitly. All processes share `JAX_COORDINATOR_ADDRESS` (host and port) and `JAX_PROCESS_COUNT`. Assign each a unique `JAX_PROCESS_INDEX` starting at zero. For data checks on a single host, use `JAX_PLATFORMS=cpu compare check local/train.yaml --paths local/paths.yaml`. The short run preserves the full warmup, decay and export schedule. The standard LIBERO recipe has no export by step 20. To serve your own short-run checkpoint, set `train.save_every` to 20 in `local/train.yaml` before training and use that same configuration for serving.

The defaults use AdamW, BF16 computation, FP32 parameter updates, global gradient clipping, a peak LR of `1e-4`, 5% warmup and cosine decay to `1e-6`. Inspect overrides with `compare show`. Updates equal `epochs × ceil(training_windows / global_batch)`. Warmup lasts `max(1, floor(steps × warmup_ratio))` updates. For a fixed step budget, set `epochs: null` and specify `steps`.

| Pool | Episodes before split | Training windows | Epochs × global batch | Updates |
| --- | ---: | ---: | ---: | ---: |
| libero | 1,712 | 277,713 | 10 × 128 | 21,700 |
| plus12 | 2,192 | 358,505 | 10 × 128 | 28,010 |
| plus24 | 2,672 | 438,567 | 10 × 128 | 34,270 |
| plus51 | 3,752 | 619,258 | 10 × 128 | 48,380 |
| rc50 | 1,199 | 311,057 | 20 × 128 | 48,620 |
| rc100 | 2,399 | 650,875 | 10 × 128 | 50,850 |
| rc200 | 4,799 | 1,336,713 | 5 × 128 | 52,220 |
| rc250 | 5,999 | 1,678,212 | 4 × 128 | 52,448 |
| robotwin | 27,500 | 6,013,555 | 5 × 1,024 | 29,365 |

These are the reference counts. RoboCasa pool names use nominal per-task counts, with 1,199 human demonstrations in total. The [experiment index](experiments.md) also lists the 5, 14 and 15 epoch variants and the 30,000-update Franka recipes.

### Validation during training

| Dataset | Held-out episodes | Validation and normalization |
| --- | --- | --- |
| LIBERO and Plus | All selected episodes train the policy | No validation loss. Augmented runs reuse the original LIBERO min/max. |
| RoboCasa | Hold out 1% per task after mixing, giving 24 / 38 / 62 / 72 episodes | Every 1,000 steps, use all held-out windows. Average within each task and then across tasks. The early `rc50` Q-VLA recipes use the global window mean. Fit z-scores on training data only. |
| RoboTwin | Global 1% split, 27,225 train and 275 held out | Every 500 steps, sample a fixed 64 windows per task. Historical normalization uses all episodes. Set `normalization_scope: train` before packing for training-only statistics. |
| Franka | Hold out 1% per task | Every 500 steps, use a fixed 64 windows per task. Fit z-scores on training data. |

Enabled protocols also validate at step zero by default. Validation fixes windows, noise and timesteps and leaves the parameters unchanged. To keep the split and skip computation, set `validation: {enabled: false}` in the recipe. For the same offline aggregation across both `rc50` policies, set `validation: {aggregation: task_mean}`. Validation loss measures prediction error. Closed-loop success measures task completion.

### Read the outputs

Training prints JSON metrics with step, loss, learning rate and gradient norm. Validation adds `validation/action_loss` and, for W-WAM, `validation/video_loss`. Under `runs/w-wam/`, look for the resolved `experiment.json`, episode IDs in `split.json`, optional window positions in `validation.json` and `bf16/<step>/{params,metadata.json,recipe.yaml,dataset.yaml,normalization.json}`. Exports occur every `save_every` updates, at enabled epoch boundaries and at the final update. These inference exports omit optimizer state. Training starts from the pretrained backbone.

## 6. Closed-loop evaluation

Use two terminals on the same host, one for the policy and one for simulation. Both use the same protocol YAML and default to port 8000. The server checks the training configuration and normalization file. The client checks the protocol digest.

**Terminal A, model environment.** This example tests W-WAM trained on original LIBERO against Plus. Pass the step directory to `--checkpoint`. For your own data, use the actual exported step.

```bash
source .venv/bin/activate
compare serve --paths local/paths.yaml \
  --checkpoint runs/w-wam/bf16/21700 --protocol configs/eval/libero-plus.yaml
```

`serve` and `predict` load the exported recipe, dataset settings, normalization and parameters. First check a single prediction with `compare predict --paths local/paths.yaml --checkpoint runs/w-wam/bf16/21700 --protocol configs/eval/libero-plus.yaml`. For release bundles see the [checkpoint guide](checkpoints.md).

**Terminal B, simulator environment.** Follow the [simulation instructions](../simulation/README.md) for the pinned checkout, assets, EGL, `PYTHONPATH` and initial states. Run a single trial first and use a new output file for the full panel.

```bash
python simulation/evaluate.py configs/eval/libero-plus.yaml --output results/check.jsonl --limit 1
python simulation/evaluate.py configs/eval/libero-plus.yaml --output results/plus.jsonl
```

For Q-VLA, use `libero-q-vla-m30-e10` and `runs/q-vla/bf16/21700` in terminal A and a fresh result path in terminal B. Change the protocol on both sides when switching benchmarks. RoboCasa also needs `--root` and `--helper`. RoboTwin needs `--root`. See [simulation commands](../simulation/README.md).

| Protocol | Trial selection | Execute / predict |
| --- | --- | --- |
| [LIBERO](../configs/eval/libero.yaml) | 4 suites × 10 tasks × 50 initial states, 2,000 trials | 10 / 32 |
| [Plus](../configs/eval/libero-plus.yaml) | 10,030 cases covering backgrounds, robot initial states, viewpoints, language, sensor noise, object layouts and lighting. The three training categories do not map one-to-one onto the seven test groups. | 10 / 32 |
| [Pro](../configs/eval/libero-pro.yaml) | 40 tasks × 5 groups × 50 trials. The environment group uses the experiment-specific panel documented in the simulation instructions. | 10 / 32 |
| [RoboCasa](../configs/eval/robocasa.yaml) | Object pool B. 50 trials for each of 24 tasks. Combine 720 seen-style and 480 unseen-style trials over all 1,200 outcomes. | 16 / 32 |
| [Clean](../configs/eval/robotwin-clean.yaml) / [Randomized](../configs/eval/robotwin-randomized.yaml) | Each uses 50 tasks × 100 expert-qualified scenes. Each task starts at seed 4,300,000 and uses unseen instructions. | 24 / 32 |
| [Franka](../configs/eval/franka.yaml) | Policy interface only. Supply the hardware controller and safety procedures separately. | 16 / 32 |

Each replan uses 10 denoising steps by default. For Kitchen-24, keep the task-local random stream and the order of all 50 trials. Restarting at an arbitrary trial changes initialization.

RoboTwin advances the seed independently for each task when the scene is unstable or the expert fails. A policy failure counts toward the 100 valid trials. Leave the candidate limit at `null`. If an error persists after a retry, [resume the same seed](../simulation/README.md#robotwin) with `--resume` and the original output path. Keep the accompanying `.seeds.jsonl` file.

The environment determines `success`. Each JSONL result includes the task, group, seed and model and protocol identifiers. Check the completed count against `expected_trials` before reporting the overall rate.

## 7. Modify the models and reproduce ablations

### How the two backbones call the same action expert implementation

JAX provides computation and automatic differentiation. Flax NNX manages modules and parameters. Each policy owns independent weights and can run without constructing the other. PyTorch handles weight loading, seeded initialization, window shuffling and preprocessing such as text encoding. See [comparison/runtime.py](../src/comparison/runtime.py) for the shared update loop.

- [W-WAM MoT](../src/w_wam/models/mot.py) uses `bind_action` to bind the layer's projections, normalization and optional cross-attention. Training can compute video and action query rows together. Standard inference reuses the current frame's K/V. Video queries cannot read actions.
- [Q-VLA](../src/q_vla/model/model.py) encodes the prefix with `encode_prefix`. Then `denoise` passes selected K/V through [ActionOps.bind_action](../src/q_vla/model/action.py). Native Qwen attention keeps 32 query and 8 K/V heads. At the expert interface each K/V head repeats three times to match 24 action query heads.
- Both paths call `ActionBlock` in [comparison/action.py](../src/comparison/action.py) for time modulation, masked attention, gated residuals, optional context attention and one FFN. The [initializer](../src/comparison/initialize.py) defaults to random expert weights with seed 0, scales the output weight by 0.1 and zeros its bias.

At training time, W-WAM takes video frames at offsets 0, 4, …, 32. The VAE encodes these frames. The first frame conditions the policy and later frames provide video targets. Q-VLA takes the current observation. For both policies the live environment supplies only the current observation, state and instruction. Joint inference synthesizes the future from noise.

**Position and time are separate.** W-WAM action RoPE starts at zero, pairs adjacent channels and uses base 10,000. Q-VLA retains Qwen's split-half pairing and base 5,000,000. For maximum valid image/text position M across the three axes, the state uses M+1 and actions start at M+2 with equal coordinates on all three axes. Both rotate Q/K and leave V unchanged. `freq_dim: 256` sets the sinusoidal flow-time feature width independently of token positions.

### Change expert dimensions

Replace `expert: {}` in `local/train.yaml` to change a single run. Edit `configs/expert.yaml` for defaults that affect both families.

```yaml
expert:
  hidden_dim: 768
  ffn_dim: 3072
```

For LIBERO, this maps 7 inputs to 768 residual channels. Q, K and V each project to `24 × 128 = 3072`. The output projects back to 768, the FFN maps `768 → 3072 → 768` and the final head returns 7 actions per step. Defaults use 1024 residual and 4096 FFN channels. Inspect `model.architecture.action` with `compare show`. Changing shapes requires retraining. Wan matches the video layer count, head count, head width and context width. Qwen requires equal head width, an expert head count divisible by the K/V count and a valid layer range.

### Ablation settings

| Experiment | Training YAML | Effect |
| --- | --- | --- |
| Standard W-WAM | `policy.joint: false`, `video_loss: 1.0` | Actions attend to the current frame and action sequence. The two flow losses are reduced separately and weighted 1:1. |
| Action-only | `policy.video_loss: 0.0` | Removes the video loss contribution while retaining the visual forward pass. |
| Joint | `policy.joint: true` | Actions can attend to noisy future video. Inference jointly denoises video and actions. |
| CA | `policy.cross_attention: true` | Adds attention to language and state in the action expert at training and inference. Video cross-attention stays in place. |
| Interp | `policy.initialization: pretrained_interpolated_action` | Interpolates Wan weights into compatible action layers. The action input and output layers keep their initialization. This configuration requires CA off. |
| Q-VLA F30 / M30 / L30 | `policy.start_layer: 0 / 3 / 6` | Connects layers 1–30 / 4–33 / 7–36 respectively, numbered from one. |

Dots denote nested YAML fields. Backbone overrides under `model` follow the corresponding family YAML. For instance, change both `model.scheduler.action_train_shift` and `model.scheduler.action_infer_shift` together for W-WAM. When changing the horizon, update W-WAM's `observation_offsets` and the evaluation `horizon` and `execute` as well.
