# Simulation

The policy server runs in the model environment. Each simulator runs in its own Python process and reports the outcome returned by the environment. Both processes read the **same protocol file**. The client compares its SHA-256 with the server before the first trial. The server listens on loopback, port 8000 by default. Use the same `--port` on both commands if running more than one pair.

| Protocol in [configs/eval](../configs/eval) | Panel | Trials | Execute / predict |
| --- | --- | ---: | ---: |
| libero | Spatial, Object, Goal, Long | 2,000 | 10 / 32 |
| libero-plus | Seven categories, one initial state per case | 10,030 | 10 / 32 |
| libero-pro | Object, swap, language, task and environment | 10,000 | 10 / 32 |
| robocasa | Kitchen-24, held-out object split B | 1,200 | 16 / 32 |
| robotwin-clean | 50 tasks, clean scenes | 5,000 | 24 / 32 |
| robotwin-randomized | 50 tasks, randomized scenes | 5,000 | 24 / 32 |
| franka | Policy interface for real-robot observations | External | 16 / 32 |

Every request contains the current RGB canvas, state and instruction. The model returns an unnormalized 32-action array. The simulator executes the first K commands or stops earlier if the environment terminates. `noise_seed` fixes the initial action noise for replanning. W-WAM uses BF16 UMT5 for evaluation. Use `uv sync --frozen --no-default-groups --extra cuda13` for GPU text encoding. `text_device: auto` selects BF16 CUDA when supported and CPU otherwise. For comparisons set `text_device` explicitly to `cuda` or `cpu` in the same protocol on both sides. With `text_cache: disabled` every replan encodes the instruction again. Q-VLA uses the [verified Qwen processor](../docs/checkpoints.md#q-vla) and ignores T5 fields.

## Dependencies

Run these examples in a fresh shell at the project root. Use the exact simulator revisions in [sources.json](sources.json). Download simulator assets separately under their upstream terms. The following shell function checks out a named Git source at the specified revision. It expects a new directory and a Python 3 interpreter.

```bash
mkdir -p external
checkout_sim() {
  local url rev
  url=$(python3 -c 'import json,sys; print(json.load(open("simulation/sources.json"))[sys.argv[1]]["upstream"])' "$1")
  rev=$(python3 -c 'import json,sys; print(json.load(open("simulation/sources.json"))[sys.argv[1]]["commit"])' "$1")
  git clone --no-checkout "$url" "external/$1" &&
    git -C "external/$1" checkout --detach "$rev"
}
```

### LIBERO family

The three checkouts export the same Python package. Put only the selected checkout on `PYTHONPATH`. Install EGL and ImageMagick with its MagickWand shared library. On Debian the corresponding system packages include `libegl1`, `imagemagick` and `libmagickwand-dev`. For headless rendering the selected device must support EGL. The examples target Linux with a compatible NVIDIA driver.

```bash
uv venv --python 3.12 .sim/libero
uv pip install --python .sim/libero/bin/python --index https://download.pytorch.org/whl/cu128 \
  torch==2.7.1+cu128 torchvision==0.22.1+cu128
uv pip install --python .sim/libero/bin/python -r simulation/requirements/libero.txt
source .sim/libero/bin/activate
python -c "from wand.api import library; import mujoco, torch; print(mujoco.__version__, torch.__version__)"
checkout_sim LIBERO-plus
export PYTHONPATH="$PWD/external/LIBERO-plus"
export LIBERO_CONFIG_PATH="$PWD/external/plus-config"
export MUJOCO_GL=egl
```

Install [Plus assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus) in that checkout as instructed upstream. If stored separately, add `--assets /path/to/assets` to the setup command. Run setup once. The upstream initial states include serialized NumPy arrays. Use the load setting below only in this simulator process and only with trusted benchmark files.

```bash
python simulation/setup_libero.py "$PYTHONPATH" "$LIBERO_CONFIG_PATH"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
python simulation/evaluate.py configs/eval/libero-plus.yaml --output results/plus-check.jsonl --limit 1
```

For standard LIBERO, use `checkout_sim LIBERO`, change both paths to that checkout and a new config directory, then invoke the same setup command. Restart the policy with `configs/eval/libero.yaml` and use that protocol for the client.

For Pro, obtain the [benchmark files](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602). Extract the `bddl_files/` and `init_files/` directories into `external/pro-data/`. Use the **PRO checkout**, including its own assets.

```bash
checkout_sim LIBERO-PRO
export PYTHONPATH="$PWD/external/LIBERO-PRO"
export LIBERO_CONFIG_PATH="$PWD/external/pro-config"
python simulation/setup_libero.py "$PYTHONPATH" "$LIBERO_CONFIG_PATH" --pro-data external/pro-data
python simulation/evaluate.py configs/eval/libero-pro.yaml --output results/pro.jsonl
```

**Environment panel used in this comparison.** The four downloaded categories are used as supplied. The fifth category uses a locally constructed 40-task environment panel. The upstream replacement selects the living room even when the original arena is already the living room. For those five tasks, the experiment uses the kitchen. The setup script writes the resulting BDDL files and generates 50 states per task with seeds 42 through 91. Keep the generated files and use that same directory for every policy. This panel choice matters when comparing Pro scores with other releases.

### RoboCasa Kitchen-24

Use a separate shell with the checkout function above. This environment pins a different MuJoCo and robosuite pair.

```bash
uv venv --python 3.10 .sim/kitchen
uv pip install --python .sim/kitchen/bin/python -r simulation/requirements/robocasa.txt
source .sim/kitchen/bin/activate
checkout_sim RoboCasa
checkout_sim DreamFree
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYNPUT_BACKEND=dummy
export PYTHONPATH="$PWD/external/RoboCasa"
```

Install the kitchen assets under the checkout's `robocasa/models/assets/` using the upstream layout. [Archive checksums](kitchen_assets.json) refer to the [asset mirror](https://huggingface.co/datasets/Tej3/robocasa-v02-kitchen-assets). The evaluator loads the pinned [DreamFree helper](https://github.com/harryjo97/dreamfree/blob/5c6d41e7fdddd5bf4a349ac17ea950d7a97c27f8/src/dreamfree/evaluation/robocasa/robocasa_utils.py) and serializes the YAML controller into a temporary file for that helper. No external controller pickle is needed.

```bash
python simulation/evaluate.py configs/eval/robocasa.yaml \
  --root external/RoboCasa --helper external/DreamFree/src/dreamfree/evaluation/robocasa/robocasa_utils.py \
  --output results/kitchen.jsonl
```

Each task starts a new random stream with seed 195. Its 50 trials run in order, ten per layout/style pair. The trial seed is `195 × index × 256`, with index starting at zero. Report the 720 seen-style and 480 unseen-style trials separately, and use all 1,200 outcomes for the overall fraction. The environment supplies the instruction after reset. To reproduce the same random stream, run a task from its beginning.

### RoboTwin

Use a separate Python 3.12 environment with CUDA development headers, a matching CUDA compiler and Vulkan support for SAPIEN. Install the upstream assets and generated task descriptions in the RoboTwin checkout. Build the pinned cuRobo against the simulator's PyTorch.

```bash
uv venv --python 3.12 .sim/twin
uv pip install --python .sim/twin/bin/python --index https://download.pytorch.org/whl/cu128 \
  torch==2.7.1+cu128 torchvision==0.22.1+cu128
uv pip install --python .sim/twin/bin/python -r simulation/requirements/robotwin.txt
source .sim/twin/bin/activate
checkout_sim RoboTwin
checkout_sim curobo
uv pip install --python .sim/twin/bin/python --no-build-isolation --no-deps -e external/curobo
python simulation/evaluate.py configs/eval/robotwin-clean.yaml --root external/RoboTwin \
  --output results/twin-clean.jsonl
```

Both protocols use unseen instructions. For domain randomization use `robotwin-randomized.yaml` on both sides and a separate output path.

Each task starts at seed 4,300,000. The expert screens consecutive candidates until the policy completes 100 valid trials. Unstable objects and failed expert plans advance the seed for that task alone. Leave `max_candidates_per_task: null` for the full benchmark. Some tasks need more than 1,000 candidates. A policy failure on a valid scene counts toward the 100 trials.

The evaluator records each rejected seed and the reason in `results/twin-clean.jsonl.seeds.jsonl`. It also records the accepted seed and instruction before the first policy call. Errors trigger one retry on the same seed. If the retry fails, correct the error and resume with the same server checkpoint, protocol, simulator and output path.

```bash
python simulation/evaluate.py configs/eval/robotwin-clean.yaml --root external/RoboTwin \
  --output results/twin-clean.jsonl --resume
```

Keep the result and seed files together. On resume, the evaluator checks the model and protocol, skips completed trials and replays any unfinished accepted trial from its initial state with the saved instruction. It never replaces an accepted trial with another seed. To compare the exact scenes across runs, match completed rows by task and seed. Two runs can accept different seeds if the expert produces different plans.

## Results

Use a new JSONL path for each run unless resuming RoboTwin. Each completed trial records the model and protocol digests, task, seed, group, step count and environment success flag. An incomplete JSONL file is a partial result. The optional `--limit` caps the total completed trials for a setup check, including any completed before a restart. The Franka protocol defines the policy interface and has no simulation driver or hardware actuation code.
