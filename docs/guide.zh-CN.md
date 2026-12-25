# 训练与评测指南

[返回首页](../README.zh-CN.md) · [English](guide.md)

在仓库根目录执行所有命令。若只需运行已有权重，先完成第 1 节，参阅[推理文件说明](checkpoints.zh-CN.md)，再跳到第 6 节。

训练配置中，`family: w-wam` 对应 W-WAM，`family: q-vla` 对应 Q-VLA。

下文从原版 LIBERO 的一次训练开始。已有对齐轨迹时，可直接运行数据准备命令。只有原始下载文件时，请先按第 3 节整理为逐轨迹文件。文末说明如何改网络、控制变量和核对实验。

### 从哪里读代码

| 目录 | 主要入口 |
| --- | --- |
| [src/comparison](../src/comparison/) | [命令行](../src/comparison/cli.py)、[配置解析](../src/comparison/config.py)、[窗口读取](../src/comparison/data/windows.py)、[动作模块](../src/comparison/action.py)、[训练](../src/comparison/runtime.py)、[验证](../src/comparison/validation.py)和[策略服务](../src/comparison/serve.py) |
| [src/w_wam](../src/w_wam/) | Wan 视频和动作分支、VAE、UMT5、[流匹配损失](../src/w_wam/objective.py)和[采样](../src/w_wam/inference.py) |
| [src/q_vla](../src/q_vla/) | 图文处理、[前缀编码与动作分支](../src/q_vla/model/model.py)、[采样](../src/q_vla/inference.py) |
| [configs](../configs/) 和 [simulation](../simulation/) | 论文实验配置、评测协议、仿真器版本和客户端 |

## 1. 安装和选择实验

模型环境面向 Linux x86-64、Python 3.12。安装 [uv](https://docs.astral.sh/uv/) 后，进入仓库根目录，按设备选择一条 `uv sync` 命令。[pyproject.toml](../pyproject.toml) 与 [uv.lock](../uv.lock) 锁定 JAX 0.11.0、Flax 0.12.8、Optax 0.2.8、PyTorch 2.14.0 和 Transformers 5.14.1。仿真器有独立依赖，在第 6 节安装。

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

`compare list` 列出 46 个实验。`init` 需要一个新目录。命令从仓库根目录读取 `configs/`，查看配置不需要下载权重。

| 文件 | 用途与修改时机 |
| --- | --- |
| [configs/training.yaml](../configs/training.yaml) | 全局训练、优化器、验证和两种策略的默认值。修改它会影响继承这些字段的实验。 |
| [configs/train/](../configs/train/) → `local/train.yaml` | 单次实验。`init` 展开 `train` 和 `policy`。`expert`、`model`、`validation` 只填写要覆盖的项。 |
| [configs/expert.yaml](../configs/expert.yaml) | 两个模型共用的动作专家形状和初始化规则。 |
| [w-wam.yaml](../configs/w-wam.yaml) / [q-vla.yaml](../configs/q-vla.yaml) | 各自的骨干结构、时间调度或位置编码。 |
| [configs/data/](../configs/data/) → `local/data.yaml` | 打包前设置任务、相机、状态与动作语义、增强抽样、验证划分和归一化。 |
| [paths.example.yaml](../configs/paths.example.yaml) → `local/paths.yaml` | 存放机器上的数据、权重和输出路径。相对路径从该文件所在目录解析。 |
| [configs/eval/](../configs/eval/) | 仿真协议。训练集名称与评测环境分别选择。 |

`compare show` 默认读取仓库数据模板。检查自定义模板或实际训练步数时，用 `--dataset-config` 明确指定相应 YAML。

## 2. 准备模型文件

编辑 `local/paths.yaml`。只需准备所选模型对应的文件。下面使用模板默认路径，位置相对于仓库根目录。

| 配置键 | 来源 | 仓库内位置 |
| --- | --- | --- |
| `wan` | [Wan2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 原生视频模型，仅放视频 safetensors 分片 | `weights/wan/video/` |
| `vae` | [Wan VAE](checkpoints.zh-CN.md) | `weights/wan/Wan2.2_VAE.safetensors` |
| `umt5` | 与[评测](checkpoints.zh-CN.md)共用的 `tokenizer/` + `text_encoder/` | `weights/wan/` |
| `qwen` | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) 模型分片、配置、分词器与处理器 | `weights/qwen/` |
| `data_root` / `output` | 准备好的数据快照 / 训练结果 | `assets/data/` / `runs/` |

W-WAM 用前三项，Q-VLA 用 `qwen`。下载时保留权重文件原名。两者都使用本地文件或已挂载目录。多机时每台主机应看到相同的数据内容和共享的输出目录。

权重和轨迹均用本地路径，可指向已挂载目录。不要写 `gs://`、`s3://` 或 HTTP 地址。读取器需要文件可随机定位。训练 Q-VLA 需完整 Qwen3-VL-8B-Instruct，包括处理器的 `chat_template.json` 或 `chat_template.jinja`。仅做推理时可用 [`compare prepare-processor`](checkpoints.zh-CN.md#q-vla) 获取并校验处理器。

## 3. 数据来源与输入格式

| 训练集 | 数据来源和取法 | 相机键 | 状态 → 动作 |
| --- | --- | --- | --- |
| LIBERO | [LIBERO-fastwam](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91)，Spatial、Object、Goal、Long 共 40 个任务，原始池 1,712 条 | `main, wrist` | 8 → 7，末端增量 |
| LIBERO-Plus 增强 | [Plus LeRobot](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot/tree/22c57433fef692b5b9ecc0795344daac7fa867a5)，按任务从三类扰动中等量抽取 | `main, wrist` | 8 → 7，末端增量 |
| RoboCasa Kitchen-24 | [Cosmos Policy 人工示范](https://huggingface.co/datasets/nvidia/RoboCasa-Cosmos-Policy/tree/ac2507f51f0ea090fd10f7780947f6941dbbf1c7) 1,199 条，按实验加入 [MimicGen](https://huggingface.co/datasets/kimtaey/robocasa_mg_gr00t_300/tree/031d34da057fd2e8ab8b5034491c6311fa09c7ce) 的部分轨迹，候选共 7,200 条 | `wrist, left, right` | 9 → 7，末端增量 |
| RoboTwin 2.0 | 50 个任务，Clean 2,500 条和 Randomized 25,000 条。[公开 LeRobot 版本](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam/tree/aac262c35d02cc71b2f6ef670bd65fd9f2bb2547)可用于准备输入，实验读取 TWP3 | `head, left_wrist, right_wrist` | 14 → 14，下一步绝对关节位置 |
| Franka | 自采真机示范，4 个任务，需自行提供 | `main, wrist` | 8 → 8，绝对关节指令和二值夹爪 |

**合并前要做的转换**

- 原版 LIBERO 的两路相机为 `observation.images.image` 与 `observation.images.wrist_image`。Plus 使用 `observation.images.front` 与 `observation.images.wrist`。打包时保持各自原始分辨率及方向，读取时统一为两张 224×224，水平拼成 224×448。Plus 夹爪用 `(1 - g) / 2` 转为原版的 0 闭、1 开。
- Plus 扰动标签来自[社区轨迹分类表](https://huggingface.co/datasets/katsukiono/libero-plus-episode-categories/tree/64d4c3244865528f8842e4a2ccc3e7a12fc51530)的 `episode_categories.csv`。通过 `episode_index` 关联 14,347 条候选，并逐条核对套件、任务文本和长度。保留原标签 `env`，不将它单独解释为纯背景或纯布局。
- RoboCasa 的人工和生成示范使用不同列定义。人工数据取 `robot_states` 和 `actions[:, :7]`。生成数据从 53 维状态中按零基下标取 `[21,22,7,8,9,13,14,15,16]`，动作取 `[:, 5:12]`，夹爪用 `2*g - 1` 映射。按动作时间戳对齐视频，去掉没有对应动作的尾帧。部署画布上半幅为 176×352 的腕部画面，下半幅为左右各 176×176 的画面，尺寸按高×宽表示。

### 把一条轨迹整理成什么样

`compare prepare` 的输入是 **JSONL 索引和逐轨迹 NPZ**。需要先按来源解码视频或图像，核对轨迹指令，将同一时刻的相机、状态和动作对齐。仓库从这个接口开始打包，未附各上游下载格式到 NPZ 的转换器。原始 LeRobot 目录、压缩包或 HDF5 不能直接传给 `--index`。

例如 `inputs/libero.jsonl` 的一行如下。示例展示字段，实际文字、编号和数组请从同一条示范读取。

```json
{"id":"fastwam-ee018b997c43-twp4-jpeg-q95-444-v1:goal:000000","suite":"goal","task":"goal/00","episode_index":0,"instruction":"open the middle drawer of the cabinet","npz":"goal/episode_000000.npz"}
```

这里的 `id` 前缀来自上游数据的版本标识。复现抽样时请保留原始轨迹 ID，两个模型使用同一套 ID。

`npz` 相对索引所在目录解析。每路相机保留独立的 RGB `uint8[T,H,W,3]` 数组，打包时使用质量 95、4:4:4 的 JPEG。以下代码假设上游已经得到对齐的数组。

```python
from pathlib import Path
import numpy as np

path = Path("inputs/goal/episode_000000.npz")
path.parent.mkdir(parents=True, exist_ok=True)
np.savez(path, main=main, wrist=wrist, state=state.astype("float32"),
         action=action.astype("float32"), timestamp=timestamp.astype("float64"))
```

- **LIBERO、RoboCasa、Franka** 使用 TWP4。`state[T,S]`、`action[T,A]`、`timestamp[T]` 逐行对应，时间戳单位为秒。只保留有对应动作的观测。LIBERO 状态依次为末端位置、轴角、两指位置。RoboCasa 依次为两指位置、末端位置、XYZW 四元数。
- **RoboTwin** 使用 TWP3。提供三路相机和 `qpos[T,14]`，每条有 `T−1` 个窗口。用整数 `id` 和该轨迹的首条训练指令 `seen[0]`，不要取评测指令。
- **自有数据** 可沿用相同接口。改 `local/data.yaml` 的 `state_dim`、`action_dim`、`camera_roles`、`padding_action_zero_dims` 和两套图像设置。`tasks: null` 使用所有任务，也可写任务键列表。相机顺序、夹爪及坐标系必须与部署一致。新增动作语义或仿真器需实现对应的读取或部署逻辑。详见[数据约定](data.md)。

## 4. 打包、抽样与文本缓存

### 原始 LIBERO

选择尚未创建的 `data_root/libero/`。下面两种策略共用一次打包结果。若只训练 Q-VLA，跳过 `cache-text` 和 W-WAM 的 `check`。

```bash
compare prepare local/train.yaml --paths local/paths.yaml --dataset-config local/data.yaml \
  --index inputs/libero.jsonl
DATA=assets/data/libero/dataset.yaml
compare show local/train.yaml --dataset-config "$DATA"
compare cache-text local/train.yaml --paths local/paths.yaml  # 可选，提前生成
compare check local/train.yaml --paths local/paths.yaml
compare check libero-q-vla-m30-e10 --paths local/paths.yaml
```

`prepare` 写出 `training_data/`、`normalization.json`、`epoch_orders.json` 和 **`dataset.yaml`**。这里的 `dataset.yaml` 包含实测窗口数和校验值。准备完成后，`cache-text`、`check`、`train` 默认从 `data_root/<dataset>/` 读取它。`check` 会验证划分、逐轮顺序、验证样本数量并解码一个训练窗口，不加载完整骨干权重。

更改全局批量、训练轮数、数据种子、轨迹清单或划分后，重新在新目录执行 `prepare`。`epoch_orders.json` 与训练计划配套，不能直接复用旧顺序。

已有**未混合的 TWP4** 数据时，可以把上面 `prepare` 的 `--index inputs/libero.jsonl` 换成 `--twp inputs/libero`。该目录应包含 `spec.json`、`tasks.json`、`manifest.jsonl` 和清单中引用的轨迹。程序将 `training_data` 链接到源目录，读取状态与动作并重新计算统计量和每轮顺序，不重复压缩图像。训练期间保持源目录可用。需要从候选池抽取增强轨迹时使用下面的双索引方式。

**W-WAM 文本**　`check` 和 `train` 首次运行会为清单里的唯一指令生成 `text/`，也可以提前执行 `compare cache-text local/train.yaml --paths local/paths.yaml --device cuda`。编码使用 BF16，缓存向量按训练格式保存为 FP16。嵌入和掩码通过内存映射读取。清单、提示模板、行索引、编码器和分词器的文件摘要、依赖版本或缓存内容不匹配时会报错。旧缓存缺少这些信息时请移走 `text/` 再生成。

`--device auto` 在 PyTorch 支持原生 BF16 的 CUDA 设备上选 GPU，否则选 CPU。设为 `cpu` 或 `cuda` 可指定生成设备，已有且校验通过的缓存直接复用。多机训练前在一台机器生成缓存并分发同一份快照。已有经过校验的缓存且训练机器没有 UMT5 文件时，可以从训练路径文件中去掉 `umt5`，此时只校验缓存和已记录的信息，无法比对外部编码器。评测仍需 UMT5，默认每次规划重新编码，`text_cache: per_prompt` 可在当前进程复用相同指令。测耗时使用 `disabled`。Q-VLA 不读取 UMT5。

做数值对照时，两次运行和每台主机都要使用同一份已准备好的数据快照，包含完整的 `text/` 目录，保留原始指令和掩码。设备、依赖版本或批量大小不同，BF16 编码结果也可能有差异。若重新生成缓存，记录这些条件并先对照向量，再判断 loss 变化是否来自模型修改。

### 加入增强示范

使用两个索引。基础索引含全部原始示范，附加索引含候选池。Plus 额外要求 `category` 字段，任务键与基础索引一致。下面两个例子各产生一份新快照。

```bash
compare prepare plus24-w-wam-standard-e14 --paths local/paths.yaml \
  --index inputs/libero.jsonl --extra-index inputs/plus.jsonl
compare prepare rc100-w-wam-standard-e10 --paths local/paths.yaml \
  --index inputs/human.jsonl --extra-index inputs/mimicgen.jsonl
```

抽样分三步，三个种子独立生效。完整规则见[轨迹选择](../src/comparison/data/selection.py)、[训练与验证划分](../src/comparison/data/episode_split.py)、[窗口打乱](../src/comparison/data/epoch_sampling.py)。

1. **选轨迹**。对每组候选，用 `mix.seed`、组名、任务键、类别（如有）和稳定轨迹 ID 计算 SHA-256 排名，取前 `quota` 条。Plus 从 `env`、`camera_pose`、`sensor_noise` 每任务每类取 4 / 8 / 17 条，对应 +12 / +24 / +51。`env` 是上游标签。RoboCasa 每任务追加 0 / 50 / 150 / 200 条生成轨迹。候选池、ID 和种子相同时，小档在划分前是大档的子集。无需发布固定 ID 清单。
2. **划分轨迹**。`episode_split.seed` 控制整条轨迹的留出。两个模型共用同一快照。扩充数据后重新划分，跨规模的验证集可以变化。
3. **遍历窗口**。按 `train.seed + epoch` 生成全局窗口排列，轮次从 0 开始。各主机和微批量按位置切分同一批。完整一轮每个有效窗口出现一次，尾批空位没有损失权重。长轨迹提供更多窗口。

更换种子、全局批量或增加轮次时，在新目录重新准备快照。计划比较 10 和 14 轮时，按 14 轮生成，同一批量和种子下可共用前 10 轮。比较配对实验时，核对两次运行的 `split.json`、数据集清单摘要、归一化摘要和前缀轮次哈希。

## 5. 训练与验证

以下两条训练命令可独立执行。每次使用新的输出名。

```bash
compare train local/train.yaml --paths local/paths.yaml --run w-wam
compare train libero-q-vla-m30-e10 --paths local/paths.yaml --run q-vla
```

单机直接启动。多机由支持 JAX 的启动器在每个进程运行同一命令并加 `--distributed`。`global_batch` 和 `micro_batch` 都指整个设备网格，后者须能整除全局批量且为总设备数的整数倍。`128 / 32 = 4` 表示每次更新累积四个微批量。验证的 `batch_size` 单独配置。

要核对前 20 步和原训练是否一致，使用新的运行名并加 `--stop-after 20`。多机启动之前在每台主机上完成数据准备或挂载同一份快照。共享目录只需准备一次。在各进程运行下列命令，单机时去掉 `--distributed`。

```bash
compare train local/train.yaml --paths local/paths.yaml --run w-wam-check --distributed --stop-after 20
```

启动器可以让 JAX 自动发现拓扑，或显式设置三个环境变量。所有进程使用相同的 `JAX_COORDINATOR_ADDRESS`（主机与端口）和 `JAX_PROCESS_COUNT`，每个进程使用不同的 `JAX_PROCESS_INDEX`，从 0 连续编号。只在单机做数据预检时可用 `JAX_PLATFORMS=cpu compare check local/train.yaml --paths local/paths.yaml`。短测保留完整的预热、衰减和导出计划。原版 LIBERO 在第 20 步停止不会导出权重，若要测试自己的短测权重，可提前在 `local/train.yaml` 中把 `train.save_every` 设为 20。推理时沿用同一份配置。

默认 AdamW，BF16 计算、FP32 参数更新，全局梯度裁剪，峰值学习率 `1e-4`，按 5% 步数预热后余弦衰减至 `1e-6`。配置各异时以 `compare show` 为准。训练步数为 `epochs × ceil(训练窗口数 / global_batch)`，预热长度为 `max(1, floor(步数 × warmup_ratio))`。固定更新次数用 `epochs: null` 并填写 `steps`。

| 数据配置 | 轨迹数（划分前） | 训练窗口 | 轮次 × 全局批量 | 更新步数 |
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

这是参考数据量。`rc50` 等数字表示每任务名义条数，人工示范总计 1,199 条。额外的 5、14、15 轮配置和 Franka 的 30,000 步配置见[实验表](experiments.md)。

### 哪些样本用于训练时验证

| 数据集 | 留出方式 | 验证损失与归一化 |
| --- | --- | --- |
| LIBERO 和 Plus | 无验证集，选中轨迹全部训练 | 不计算验证损失。增强实验固定使用原始 LIBERO 的 min/max。 |
| RoboCasa | 混合后按任务留出 1%，四档分别 24 / 38 / 62 / 72 条 | 每 1,000 步遍历全部验证窗口。默认先对任务内求均值再等权平均任务。`rc50` 的 Q-VLA 保留早期全窗口均值设置。z-score 只用训练集。 |
| RoboTwin | 全局留出 1%，训练 27,225 条，验证 275 条 | 每 500 步，每任务固定 64 个窗口。历史归一化统计包含全体轨迹。严格只用训练集时先设 `normalization_scope: train` 再打包。 |
| Franka | 每任务留出 1% | 每 500 步，每任务固定 64 个窗口。训练集 z-score。 |

启用验证的配置默认在第 0 步也计算一次。验证固定窗口、噪声与时间步，不更新参数。只想保留划分时，在训练 YAML 设置 `validation: {enabled: false}`。比较 `rc50` 两个模型的离线指标时，可统一设置 `validation: {aggregation: task_mean}`。验证损失和仿真成功率分别度量预测误差与闭环任务结果。

### 如何读取结果

训练过程在标准输出打印 JSON，包含步数、损失、学习率和梯度范数。启用验证时还会输出 `validation/action_loss`，W-WAM 另有 `validation/video_loss`。`runs/w-wam/` 内包含展开配置 `experiment.json`、轨迹划分 `split.json`、可选的验证窗口 `validation.json`，以及 `bf16/<step>/{params,metadata.json,recipe.yaml,dataset.yaml,normalization.json}`。按 `save_every`、启用的轮次边界和最后一步导出。导出内容用于推理，不含优化器状态。训练入口从预训练骨干开始。

## 6. 闭环测试

在同一主机开两个终端，分别运行策略和仿真器。两端使用同一份评测 YAML，默认端口 8000。服务会校验训练配置和归一化文件，客户端会校验协议摘要。

**终端 A，模型环境。** 以原始 LIBERO 训练出的 W-WAM 在 Plus 上测试为例。`--checkpoint` 传步数目录。自有数据请换成实际导出步数。

```bash
source .venv/bin/activate
compare serve --paths local/paths.yaml \
  --checkpoint runs/w-wam/bf16/21700 --protocol configs/eval/libero-plus.yaml
```

`serve` 和 `predict` 自动加载导出目录里的训练配置、数据配置、归一化和参数。可先运行 `compare predict --paths local/paths.yaml --checkpoint runs/w-wam/bf16/21700 --protocol configs/eval/libero-plus.yaml` 检查单次输出。发布包的使用方法见[权重指南](checkpoints.zh-CN.md)。

**终端 B，仿真环境。** 按[仿真环境说明](../simulation/README.md)安装对应版本、下载资产、配置 EGL、`PYTHONPATH` 和初始状态。先跑一次检查，再使用新的输出文件跑完整测试。

```bash
python simulation/evaluate.py configs/eval/libero-plus.yaml --output results/check.jsonl --limit 1
python simulation/evaluate.py configs/eval/libero-plus.yaml --output results/plus.jsonl
```

测试 Q-VLA 时，将 A 端的训练配置替换成 `libero-q-vla-m30-e10`、权重目录替换成 `runs/q-vla/bf16/21700`，B 端换新的结果路径。切换基准时两端同步更换协议。RoboCasa 需附加 `--root` 和 `--helper`，RoboTwin 需 `--root`，完整命令见[仿真说明](../simulation/README.md)。

| 协议 | 测试样本如何确定 | 每次执行 / 预测 |
| --- | --- | --- |
| [LIBERO](../configs/eval/libero.yaml) | 4 套件 × 10 任务 × 50 个初始状态，共 2,000 次 | 10 / 32 |
| [Plus](../configs/eval/libero-plus.yaml) | 10,030 个案例，覆盖背景、机器人初态、视角、语言、传感器噪声、物体布局、光照。训练的三种增强与七个测试分组没有一一对应关系。 | 10 / 32 |
| [Pro](../configs/eval/libero-pro.yaml) | 40 个任务 × 5 个分组 × 50 次。环境组使用本实验生成的面板，生成方法见仿真说明。 | 10 / 32 |
| [RoboCasa](../configs/eval/robocasa.yaml) | 物体池 B。24 个任务各 50 次，已见风格 720 次、未见风格 480 次。总体按 1,200 次汇总。 | 16 / 32 |
| [Clean](../configs/eval/robotwin-clean.yaml) / [Randomized](../configs/eval/robotwin-randomized.yaml) | 各 50 任务 × 100 个通过专家检查的场景。各任务从种子 4,300,000 开始，使用未见指令。 | 24 / 32 |
| [Franka](../configs/eval/franka.yaml) | 仅提供策略接口，真机控制器和安全流程由使用者接入 | 16 / 32 |

每次重规划默认去噪 10 步。RoboCasa 按任务建立随机数流，每个任务的 50 次要依次执行，从中途单独启动会改变初始化。

RoboTwin 各任务独立遍历种子。物体不稳定或专家规划失败时，该任务尝试下一个种子。策略在有效场景上失败仍计入 100 次。请将候选上限保留为 `null`。遇到异常时会在同一种子上重试一次，若仍报错，修复后在原命令末尾加 `--resume` [接着评测](../simulation/README.md#robotwin)。保留原结果文件及配套的 `.seeds.jsonl` 文件，已接受但尚未完成的场景会沿用原种子和原指令从头执行。

环境返回的 `success` 决定单次结果。逐条 JSONL 保存任务、分组、种子与模型和协议摘要。请核对完成数与 `expected_trials` 再报告总成功率。

## 7. 如何修改模型及复现实验

### 两套骨干如何使用同一个动作专家实现

模型使用 JAX 计算和自动微分，Flax NNX 管理模块与参数。两套策略各自持有参数，训练其中一套时无需构建另一套。PyTorch 用于读取预训练权重、可复现的随机初始化、窗口打乱和文本等预处理。优化器和更新逻辑见 [comparison/runtime.py](../src/comparison/runtime.py)。

- [W-WAM 的 MoT](../src/w_wam/models/mot.py) 通过 `bind_action` 绑定本层的投影、归一化和可选的 cross-attention。训练时可同时计算视频和动作的注意力行，基线推理复用当前帧的 K/V。视频查询不能读取动作。
- [Q-VLA](../src/q_vla/model/model.py) 的 `encode_prefix` 先计算前缀，`denoise` 通过 [ActionOps.bind_action](../src/q_vla/model/action.py) 传入选中层的 K/V。Qwen 本身保留 32 个查询头和 8 个 K/V 头。连接动作专家时，每个 K/V 头重复 3 次，匹配 24 个动作查询头。
- 两条路径进入 [comparison/action.py](../src/comparison/action.py) 的 `ActionBlock`，执行时间调制、带掩码注意力、门控残差、可选上下文注意力和一次 FFN。初始化见 [initialize.py](../src/comparison/initialize.py)。默认用种子 0 随机初始化动作专家，输出层权重乘 0.1，偏置清零。

训练时，W-WAM 取相对第 0、4、…、32 帧，经 VAE 编码，首帧提供条件，其余帧用于视频监督。Q-VLA 读取当前观测。部署时，两种模型都只从环境接收当前画面、状态与指令。Joint 从噪声生成未来视频。

**位置与时间分开处理。** W-WAM 动作 RoPE 从 0 开始，基数 10,000，相邻通道配对。Q-VLA 继承 Qwen 的分半配对和基数 5,000,000。若有效图文前缀三轴的最大位置为 M，状态在 M+1，第一个动作在 M+2，各动作位置在三轴取相同值。两者旋转 Q/K，V 不旋转。`freq_dim: 256` 控制流匹配时间步的正弦特征，与 token 位置无关。

### 修改形状

在 `local/train.yaml` 替换 `expert: {}`。只改一份训练配置只影响该实验。要同时改变两种模型的默认值，可改 `configs/expert.yaml`。

```yaml
expert:
  hidden_dim: 768
  ffn_dim: 3072
```

以 LIBERO 为例，输入层从 7 维映射到 768 维，Q/K/V 各映射至 `24 × 128 = 3072`，输出投影回到 768，FFN 为 `768 → 3072 → 768`，最后回归 7 维动作。默认残差宽度 1024，FFN 宽度 4096。用 `compare show` 检查 `model.architecture.action`。形状变化需要重新训练。Wan 要求动作专家与视频层数、头数、头维和上下文宽度匹配。Qwen 要求每头宽度一致、动作头数是 K/V 头数的倍数、所选层区间有效。

### 对照实验中的开关

| 实验 | 训练 YAML 中的设置 | 生效位置 |
| --- | --- | --- |
| W-WAM 基线 | `policy.joint: false`，`video_loss: 1.0` | 动作关注当前帧和动作序列。视频与动作损失分别归约后以 1:1 加权。 |
| Action-only | `policy.video_loss: 0.0` | 去掉视频损失贡献，保留视觉前向。 |
| Joint | `policy.joint: true` | 动作可以关注加噪的未来视频，推理时视频与动作共同去噪。 |
| CA | `policy.cross_attention: true` | 动作专家在训练和推理中增加对指令和状态的注意力。视频侧保持原状。 |
| Interp | `policy.initialization: pretrained_interpolated_action` | 用 Wan 权重插值初始化兼容的动作层，保留动作输入与输出层。该配置要求关闭 CA。 |
| Q-VLA F30 / M30 / L30 | `policy.start_layer: 0 / 3 / 6` | 分别连接第 1–30 / 4–33 / 7–36 层。 |

表中点号表示 YAML 层级。修改骨干设置时，在训练文件的 `model` 下沿用对应骨干文件的结构。例如修改 W-WAM 动作时间偏移时同步指定 `model.scheduler.action_train_shift` 和 `model.scheduler.action_infer_shift`。更改动作长度时还需同步 W-WAM 的 `observation_offsets` 和评测的 `horizon`、`execute`。
