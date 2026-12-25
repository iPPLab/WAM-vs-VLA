<h1 align="center">WAM Beats VLA on Most Tasks in a Controlled Comparison</h1>

<p align="center">
  Ying Wu<sup>1</sup> · Boxuan Dong<sup>1</sup> · Heshuai Li<sup>1</sup> · Xuanchen Liu<sup>1</sup> · Yuanhao Guo<sup>1</sup><br>
  Junyi Hu<sup>2</sup> · Weijia Wu<sup>3</sup> · Zhenxiong Tan<sup>3</sup> · Weihao Yu<sup>1</sup>
</p>
<p align="center">
  <sup>1</sup>Peking University &nbsp; <sup>2</sup>Southern University of Science and Technology &nbsp; <sup>3</sup>National University of Singapore
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.41454"><strong>Paper</strong></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/ipplab/WAM-vs-VLA"><strong>Checkpoints</strong></a>
</p>
<p align="center">
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> ·
  <a href="docs/checkpoints.md">Inference</a> · <a href="docs/guide.md">Training</a> ·
  <a href="simulation/README.md">Evaluation</a> · <a href="#citation">Citation</a>
</p>

**How much does a robot policy gain from learning to predict future video?** We compare a world action model (**W-WAM**) and a vision-language-action model (**Q-VLA**) on the same demonstrations. We match the action expert architecture, observation token count and training schedule within each experiment. Each policy trains its own expert and backbone.

W-WAM wins **62 of 114** simulated tasks, ties on 20 and loses on 32. Its lead grows under perturbations. In six ablations, removing video supervision puts W-WAM behind Q-VLA every time.

![Q-VLA and W-WAM architectures and task success under standard and perturbed conditions](docs/figures/overview.png)

This repository contains the JAX/Flax NNX implementations, 46 training recipes and simulation clients. The [checkpoint index](docs/checkpoints.md) lists the ten simulation policies selected for release.

## What changes between policies?

| | [W-WAM](src/w_wam/) | [Q-VLA](src/q_vla/) |
|---|---|---|
| Pretrained backbone | Wan2.2-TI2V-5B with frozen UMT5-XXL | Qwen3-VL-8B-Instruct |
| Information available to the expert | Current-frame keys and values from the video backbone | Multimodal keys and values from layers 4–33 (M30) |
| Training objective | Action and future-video flow matching | Action flow matching |
| Standard inference | Predict 32 actions from the current observation | Predict 32 actions from the current observation |

We built **W-WAM** on [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX). To match Q-VLA, we replaced the interpolated action expert initialization with random initialization and removed the action blocks’ separate cross-attention to text and robot state. The video backbone still receives both inputs. The action expert reads that context through the current frame.

Both policies use the same **638M-parameter, 30-layer [action expert](src/comparison/action.py)** design with independently trained weights. JAX and Flax NNX implement both policies. The [expert ablations](docs/experiments.md#action-expert-design) restore each of the two features separately.

## Results

Success rates (%) from the paper. Q-VLA denotes M30 throughout this table. The same original LIBERO checkpoints are evaluated on LIBERO, Plus and Pro without further training.

| Evaluation | Trials per policy | W-WAM | Q-VLA | Gap (pp) |
|---|---:|---:|---:|---:|
| LIBERO | 2,000 | **97.30** | 96.25 | +1.05 |
| RoboTwin 2.0 · Clean + Randomized | 10,000 | **91.91** | 89.06 | +2.85 |
| RoboCasa Kitchen-24 · held-out objects | 1,200 | **60.25** | 57.25 | +3.00 |
| LIBERO-Plus | 10,030 | **71.05** | 64.62 | +6.43 |
| LIBERO-Pro | 10,000 | **43.55** | 34.47 | +9.08 |
| Franka · standard | 100 | **78.00** | 72.00 | +6.00 |
| Franka · distractors | 120 | **40.00** | 26.67 | +13.33 |

Each of the 40 LIBERO, 50 RoboTwin and 24 RoboCasa tasks contributes one vote to the 114-task comparison. We average the two RoboTwin conditions before counting wins. With all perturbations pooled per task, W-WAM wins 29 of 40 tasks on Plus and 32 of 40 on Pro.

<details>
<summary>Wins, ties and losses against three Q-VLA layer selections</summary>

![Task outcomes for W-WAM against Q-VLA M30, F30 and L30](docs/figures/task-outcomes.png)

F30 connects the action expert to layers 1–30, M30 to 4–33 and L30 to 7–36. The task–category rows count each perturbation separately. The bottom rows aggregate trials within each task.
</details>

### What happens when demonstrations increase?

- **RoboCasa, similar update budgets.** Increasing demonstrations from about 100 to 200 per task and reducing training from ten to five epochs raises W-WAM from **60.25% to 64.92%**. Q-VLA falls from **57.25% to 51.50%**. Both scales use the same held-out object pool and five kitchens.
- **LIBERO-Plus, ten epochs at every scale.** Adding just 12 demonstrations per task raises W-WAM from **71.05% to 86.23%** and Q-VLA from **64.62% to 74.69%**. With 51 additional demonstrations the two reach **87.79%** and **75.25%**. The additions cover environment, camera and sensor perturbations. Gains vary across the seven test categories.

### How does video supervision change the ranking?

**Video supervision reverses the ranking against Q-VLA in all six settings** (Section 5.2). With the same pretrained video backbone and inference procedure, W-WAM trails Q-VLA without video co-training (w/o VCT) and overtakes it when trained to predict future video (Standard). This change adds **10.65–16.00 percentage points**. Letting actions attend to future video tokens during both training and inference (Joint) adds a further **0.50–4.67 points**.

**W-WAM Joint > W-WAM Standard > Q-VLA (M30) > W-WAM w/o VCT**

| Evaluation (success %) | Training data | Joint | Standard | Q-VLA (M30) | w/o VCT |
|---|---|---:|---:|---:|---:|
| LIBERO | Original LIBERO | **98.30** | 97.30 | 96.25 | 86.65 |
| LIBERO-Plus | Original LIBERO | **73.00** | 71.05 | 64.62 | 58.53 |
| LIBERO-Plus | LIBERO + 24 per task | **90.31** | 87.17 | 75.07 | 73.04 |
| LIBERO-Pro | Original LIBERO | **46.22** | 43.55 | 34.47 | 30.04 |
| RoboCasa | Human only (1×) | **54.00** | 49.33 | 47.00 | 38.58 |
| RoboCasa | Human + generated (2×) | **60.75** | 60.25 | 57.25 | 44.25 |

## Quick start

Check both configurations on a Linux x86-64 machine with Python 3.12 and [uv](https://docs.astral.sh/uv/). This step runs on CPU without model weights, training data or a simulator.

```bash
git clone https://github.com/iPPLab/WAM-vs-VLA.git
cd WAM-vs-VLA
uv sync --frozen
source .venv/bin/activate
compare list
compare show libero-w-wam-standard-e10
compare show libero-q-vla-m30-e10
```

Both recipes use 21,700 updates, a global batch of 128 and a 32-step horizon. For TPU training use `uv sync --frozen --extra tpu`. For JAX and BF16 UMT5 together on CUDA 13 use `uv sync --frozen --no-default-groups --extra cuda13`. Install the simulator separately.

### First prediction from a trained policy

The [checkpoint guide](docs/checkpoints.md) lists ten policies. This example downloads one Q-VLA checkpoint from the [model repository](https://huggingface.co/ipplab/WAM-vs-VLA) and about 7 MB of processor files from Qwen. It requires no training data, Qwen backbone download or T5.

```bash
MODEL=libero-q-vla-m30-e10
hf download ipplab/WAM-vs-VLA --include "$MODEL/**" --local-dir bundles
RUN="bundles/$MODEL"
compare prepare-processor --checkpoint "$RUN"
compare verify --checkpoint "$RUN"
compare predict --checkpoint "$RUN" --protocol configs/eval/libero-plus.yaml
compare serve --checkpoint "$RUN" --protocol configs/eval/libero-plus.yaml
```

`verify` checks the files. `predict` checks for finite actions of shape `[32, 7]` on a synthetic observation. `serve` starts the policy server. For success rates run the [simulator](simulation/README.md) in a second terminal with the same protocol. W-WAM needs a [shared VAE and UMT5](docs/checkpoints.md). Its trained video backbone is already in the export.

| Goal | Start here |
|---|---|
| Train on LIBERO | [Install, prepare episodes and train](docs/guide.md). Start with `compare init libero-w-wam-standard-e10 local` in the repository root. |
| Prepare data | [Dataset sources and input formats](docs/data.md). Convert raw demonstrations to aligned episode arrays and an index, or supply an existing unmixed TWP4 snapshot. |
| Evaluate a trained policy | [Checkpoint layout and serving](docs/checkpoints.md) → [simulator setup](simulation/README.md). Match the protocol on both sides and run one rollout before the full benchmark. |
| Reproduce an ablation | [Experiment index](docs/experiments.md) · [action expert](configs/expert.yaml) · [training defaults](configs/training.yaml) · [evaluation protocols](configs/eval/) |

## Citation

To cite our comparison of W-WAM and Q-VLA, use the following entry.

```bibtex
@misc{wu2026wambeatsvla,
  title = {{WAM} Beats {VLA} on Most Tasks in a Controlled Comparison},
  author = {Wu, Ying and Dong, Boxuan and Li, Heshuai and Liu, Xuanchen and
            Guo, Yuanhao and Hu, Junyi and Wu, Weijia and Tan, Zhenxiong and Yu, Weihao},
  year = {2026},
  eprint = {2612.41454},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.41454}
}
```

If you use W-WAM, please also cite [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX) and the [Fast-WAM paper](https://arxiv.org/abs/2603.16666). Please cite the [benchmarks](simulation/README.md) you use and [DreamFree](https://arxiv.org/abs/2611.04527) if you use our RoboCasa evaluation.

## Acknowledgments

We thank the [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX) team for the JAX implementation we adapted for W-WAM. We thank the DreamFree authors for their [RoboCasa evaluation code](https://github.com/harryjo97/dreamfree/blob/5c6d41e7fdddd5bf4a349ac17ea950d7a97c27f8/src/dreamfree/evaluation/robocasa/robocasa_utils.py), which we use to create and reset environments, prepare observations and adapt actions.

We also thank the developers of [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and the [simulation benchmarks](simulation/README.md).

This research was supported in part with Cloud TPUs from Google's TPU Research Cloud (TRC).

## License

The original code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream terms. Weights, datasets and simulation assets have separate terms. The planned release excludes physical-robot checkpoints and demonstrations.
