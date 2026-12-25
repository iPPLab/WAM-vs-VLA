<h1 align="center">WAM Beats VLA on Most Tasks in a Controlled Comparison</h1>

<p align="center">
  Ying Wu<sup>1</sup> · Boxuan Dong<sup>1</sup> · Heshuai Li<sup>1</sup> · Xuanchen Liu<sup>1</sup> · Yuanhao Guo<sup>1</sup><br>
  Junyi Hu<sup>2</sup> · Weijia Wu<sup>3</sup> · Zhenxiong Tan<sup>3</sup> · Weihao Yu<sup>1</sup>
</p>
<p align="center">
  <sup>1</sup>北京大学 &nbsp; <sup>2</sup>南方科技大学 &nbsp; <sup>3</sup>新加坡国立大学
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.41454"><strong>Paper</strong></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/ipplab/WAM-vs-VLA"><strong>Checkpoints</strong></a>
</p>
<p align="center">
  <a href="README.md">English</a> ·
  <a href="#主要结果">主要结果</a> · <a href="#快速开始">快速开始</a> ·
  <a href="docs/checkpoints.zh-CN.md">推理指南</a> · <a href="docs/guide.zh-CN.md">训练指南</a> ·
  <a href="simulation/README.md">仿真评测</a> · <a href="#引用">引用</a>
</p>

**让机器人在训练时学习预测未来画面，能提升多少操作成功率？** 我们用相同的机器人示范训练世界动作模型 **W-WAM** 和视觉语言动作模型 **Q-VLA**。每组实验中，两者采用相同的动作专家结构、单次观测的视觉 token 数和训练计划，各自独立训练骨干与动作专家。

在 114 个仿真任务中，W-WAM **赢 62 个，持平 20 个，落后 32 个**。加入环境扰动后，两者的成功率差距进一步扩大。去掉视频监督后，W-WAM 在六组消融实验中都落后于 Q-VLA。

![Q-VLA 与 W-WAM 的结构，以及标准和扰动条件下的成功率](docs/figures/overview.png)

仓库提供 JAX / Flax NNX 实现、46 份训练配置和仿真评测客户端。[权重索引](docs/checkpoints.zh-CN.md)列出了计划开放的十套仿真模型。

## 两个模型如何对齐

| | [W-WAM](src/w_wam/) | [Q-VLA](src/q_vla/) |
|---|---|---|
| 预训练骨干 | Wan2.2-TI2V-5B，配合冻结的 UMT5-XXL | Qwen3-VL-8B-Instruct |
| 动作专家读取的信息 | 视频骨干中当前帧的键和值 | 图文骨干第 4–33 层的键和值（M30） |
| 训练目标 | 动作与未来视频的流匹配损失 | 动作流匹配损失 |
| 标准版推理 | 从当前观测直接预测 32 步动作 | 从当前观测直接预测 32 步动作 |

**W-WAM 基于组内的 [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX) 改造。** 为了与 Q-VLA 对齐，我们把动作专家的插值初始化改为随机初始化，并移除动作块中单独读取文本和机器人状态的交叉注意力层。视频骨干仍接收这两项输入，动作专家通过当前帧获取这些信息。

两个模型均用 JAX 和 Flax NNX 实现，采用相同的 **30 层、6.38 亿参数的[动作专家](src/comparison/action.py)** 设计，各自独立训练权重。我们在[动作专家消融](docs/experiments.md#action-expert-design)中分别恢复插值初始化和交叉注意力，考察两项改动各自的影响。

## 主要结果

下表列出论文中的任务成功率。Q-VLA 指 M30。原版 LIBERO、Plus 和 Pro 使用同一对原始 LIBERO 权重，后两项测试前没有额外微调。

| 评测 | 每个模型的试验数 | W-WAM（%） | Q-VLA（%） | 差值（百分点） |
|---|---:|---:|---:|---:|
| LIBERO | 2,000 | **97.30** | 96.25 | +1.05 |
| RoboTwin 2.0 · Clean 与 Randomized | 10,000 | **91.91** | 89.06 | +2.85 |
| RoboCasa Kitchen-24 · 未见物体 | 1,200 | **60.25** | 57.25 | +3.00 |
| LIBERO-Plus | 10,030 | **71.05** | 64.62 | +6.43 |
| LIBERO-Pro | 10,000 | **43.55** | 34.47 | +9.08 |
| Franka 真机 · 标准场景 | 100 | **78.00** | 72.00 | +6.00 |
| Franka 真机 · 加入干扰物 | 120 | **40.00** | 26.67 | +13.33 |

114 个任务包括 LIBERO 的 40 个、RoboTwin 的 50 个和 RoboCasa 的 24 个。RoboTwin 先将两种条件等权平均，再按任务统计胜负。将各种扰动下的试验按任务汇总后，W-WAM 在 Plus 上赢得 29/40 个任务，在 Pro 上赢得 32/40 个任务。

<details>
<summary>展开查看 W-WAM 对比 Q-VLA 三种连接层的胜、平、负统计</summary>

![W-WAM 对比 Q-VLA 的 M30、F30 和 L30](docs/figures/task-outcomes.png)

F30、M30 和 L30 分别连接第 1–30、4–33 和 7–36 层。图中按「任务 × 扰动类别」统计时，同一任务可以计入多次。最下方两行汇总了每个任务在所有扰动下的试验。
</details>

### 增加训练数据后，表现如何变化？

- **RoboCasa 保持近似相同的更新预算。** 每任务从约 100 条示范扩至 200 条，训练从 10 轮降到 5 轮。W-WAM 从 **60.25% 升至 64.92%**，Q-VLA 从 **57.25% 降至 51.50%**。两次测试使用相同的未见物体池和五个厨房场景。
- **LIBERO-Plus 固定训练 10 轮。** 每任务增加 12 条示范时，W-WAM 从 **71.05% 升至 86.23%**，Q-VLA 从 **64.62% 升至 74.69%**。每任务增加 51 条时，两者分别达到 **87.79%** 和 **75.25%**。新增数据来自环境、相机视角和传感器噪声三类扰动，在七类测试上的收益并不均匀。

### 视频监督如何改变模型排名？

**论文第 5.2 节的六组实验中，视频监督都逆转了 W-WAM 与 Q-VLA 的排名。** 在预训练视频骨干和推理流程相同的条件下，去掉视频联合训练损失（w/o VCT）时，W-WAM 的总体成功率低于 Q-VLA。恢复训练时的未来视频预测（Standard）后，成功率提高 **10.65–16.00 个百分点**，六组均反超 Q-VLA。进一步让动作在训练和推理时都关注未来视频 token（Joint），成功率再提高 **0.50–4.67 个百分点**。

**W-WAM Joint > W-WAM Standard > Q-VLA（M30）> W-WAM w/o VCT**

| 评测（成功率 %） | 训练数据 | Joint | Standard | Q-VLA（M30） | w/o VCT |
|---|---|---:|---:|---:|---:|
| LIBERO | 原始 LIBERO | **98.30** | 97.30 | 96.25 | 86.65 |
| LIBERO-Plus | 原始 LIBERO | **73.00** | 71.05 | 64.62 | 58.53 |
| LIBERO-Plus | 每任务新增 24 条 | **90.31** | 87.17 | 75.07 | 73.04 |
| LIBERO-Pro | 原始 LIBERO | **46.22** | 43.55 | 34.47 | 30.04 |
| RoboCasa | 仅人工示范（1×） | **54.00** | 49.33 | 47.00 | 38.58 |
| RoboCasa | 人工与生成示范（2×） | **60.75** | 60.25 | 57.25 | 44.25 |

## 快速开始

在 Linux x86-64 上准备 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。以下命令在 CPU 上检查两个基线的配置，无需下载模型、训练数据或模拟器。

```bash
git clone https://github.com/iPPLab/WAM-vs-VLA.git
cd WAM-vs-VLA
uv sync --frozen
source .venv/bin/activate
compare list
compare show libero-w-wam-standard-e10
compare show libero-q-vla-m30-e10
```

两份配置均应显示 21,700 次更新、全局批量 128 和 32 步动作预测长度。训练可选 `uv sync --frozen --extra tpu`。在 CUDA 13 上同时使用 JAX 和 GPU 版 BF16 UMT5，执行 `uv sync --frozen --no-default-groups --extra cuda13`。仿真器单独安装。

### 从已训练权重生成第一组动作

[权重指南](docs/checkpoints.zh-CN.md)列出了十个模型。以下示例从 [Hugging Face 模型库](https://huggingface.co/ipplab/WAM-vs-VLA) 只下载一份 Q-VLA 权重，首次运行从 Qwen 官方获取约 7 MB 的处理器文件，无需训练数据、Qwen 基座或 T5。

```bash
MODEL=libero-q-vla-m30-e10
hf download ipplab/WAM-vs-VLA --include "$MODEL/**" --local-dir bundles
RUN="bundles/$MODEL"
compare prepare-processor --checkpoint "$RUN"
compare verify --checkpoint "$RUN"
compare predict --checkpoint "$RUN" --protocol configs/eval/libero-plus.yaml
compare serve --checkpoint "$RUN" --protocol configs/eval/libero-plus.yaml
```

`verify` 校验权重，`predict` 用合成观测检查动作形状 `[32, 7]` 和数值，`serve` 启动服务。要测成功率，在另一个终端按[仿真说明](simulation/README.md)运行同一份协议。W-WAM 只需另备[共享的 VAE 和 UMT5](docs/checkpoints.zh-CN.md)，无需重复下载 Wan 视频骨干。

| 目标 | 操作入口 |
|---|---|
| 训练 LIBERO 策略 | 按[中文训练指南](docs/guide.zh-CN.md)准备环境和轨迹。在仓库根目录运行 `compare init libero-w-wam-standard-e10 local` 生成本地配置。 |
| 整理数据 | 参照[数据来源与格式](docs/data.md)，将原始示范转换为对齐的逐轨迹数组和索引，或使用已有的未混合 TWP4 数据。 |
| 评测已有权重 | 按[权重目录与推理服务](docs/checkpoints.zh-CN.md)启动模型，再安装[仿真环境](simulation/README.md)。两端使用相同的协议文件，先完成一轮试跑再评测全量。 |
| 复现实验 | [实验配置索引](docs/experiments.md) · [动作专家](configs/expert.yaml) · [训练默认值](configs/training.yaml) · [评测协议](configs/eval/) |

## 引用

引用我们对 W-WAM 与 Q-VLA 的对比研究时，请使用以下条目。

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

如果使用 W-WAM，请同时引用 [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX) 和 [Fast-WAM 论文](https://arxiv.org/abs/2603.16666)。请引用实验中使用的[评测基准](simulation/README.md)。如果使用本项目的 RoboCasa 评测流程，请同时引用 [DreamFree 论文](https://arxiv.org/abs/2611.04527)。

## 致谢

感谢 [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX) 团队提供的 JAX 实现，我们在此基础上开发了 W-WAM。感谢 DreamFree 作者提供的 [RoboCasa 评测代码](https://github.com/harryjo97/dreamfree/blob/5c6d41e7fdddd5bf4a349ac17ea950d7a97c27f8/src/dreamfree/evaluation/robocasa/robocasa_utils.py)，我们用它创建和重置环境、处理观测并适配动作。

也感谢 [Wan2.2](https://github.com/Wan-Video/Wan2.2)、[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) 及各[仿真基准](simulation/README.md)的开发团队。

本研究获得 Google TPU Research Cloud（TRC）提供的部分 Cloud TPU 算力支持。

## 许可证

本项目原创代码采用 [MIT 许可证](LICENSE)。上游代码的许可见[第三方声明](THIRD_PARTY_NOTICES.md)。模型权重、数据集和仿真资产分别遵循各自的使用条款。本次发布范围不包含真机模型权重和示范数据。
