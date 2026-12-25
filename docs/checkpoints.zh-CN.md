# 仿真权重索引

[项目介绍](../README.zh-CN.md) · [English](checkpoints.md) · [训练指南](guide.zh-CN.md)

[模型库](https://huggingface.co/ipplab/WAM-vs-VLA)按训练集和模型分别列出十份 BF16 推理权重。下表链接指向训练配置，下载时只选择一个配置名。

| 训练集 | 轮次 | 最终步数 | W-WAM | Q-VLA（M30） |
|---|---:|---:|---|---|
| `libero` | 10 | 21,700 | [libero-w-wam-standard-e10](../configs/train/libero-w-wam-standard-e10.yaml) | [libero-q-vla-m30-e10](../configs/train/libero-q-vla-m30-e10.yaml) |
| `robotwin` | 5 | 29,365 | [robotwin-w-wam-standard-e5](../configs/train/robotwin-w-wam-standard-e5.yaml) | [robotwin-q-vla-m30-e5](../configs/train/robotwin-q-vla-m30-e5.yaml) |
| `rc100` | 10 | 50,850 | [rc100-w-wam-standard-e10](../configs/train/rc100-w-wam-standard-e10.yaml) | [rc100-q-vla-m30-e10](../configs/train/rc100-q-vla-m30-e10.yaml) |
| `rc200` | 5 | 52,220 | [rc200-w-wam-standard-e5](../configs/train/rc200-w-wam-standard-e5.yaml) | [rc200-q-vla-m30-e5](../configs/train/rc200-q-vla-m30-e5.yaml) |
| `plus51` | 10 | 48,380 | [plus51-w-wam-standard-e10](../configs/train/plus51-w-wam-standard-e10.yaml) | [plus51-q-vla-m30-e10](../configs/train/plus51-q-vla-m30-e10.yaml) |

- **LIBERO** 主实验用原始数据训练的同一份权重分别评测[原版](../configs/eval/libero.yaml)、[Plus](../configs/eval/libero-plus.yaml) 和 [Pro](../configs/eval/libero-pro.yaml)。增强实验另选 `plus51`，每个任务在三类扰动中各加 17 条轨迹。
- **RoboTwin 2.0** 的 [Clean](../configs/eval/robotwin-clean.yaml) 和 [Randomized](../configs/eval/robotwin-randomized.yaml) 共用每个模型的同一份权重。
- **RoboCasa** 主实验使用 `rc100`，扩展实验使用 `rc200`。数字表示每个任务的近似示范条数。两组都在 [Kitchen-24](../configs/eval/robocasa.yaml) 上使用未见物体评测。

## 最少需要哪些文件

按[安装说明](guide.zh-CN.md)准备模型环境，在仓库根目录执行命令。把所需权重放在 `bundles/<配置名>/` 下，保留 `params/` 的整个目录结构和隐藏文件。每份发布包都包含 `recipe.yaml`、`dataset.yaml`、`normalization.json`、`metadata.json` 和 `checksums.json`，用于匹配训练配置、动作尺度、步数和参数清单。推理无需训练轨迹和优化器状态。

### Q-VLA

下载一份权重后执行 `compare prepare-processor`。首次从 [Qwen 官方固定版本](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) 获取六个文件（约 7 MB），用锁定的 Transformers 版本导出分词器、处理器配置和指令模板，并逐个核对 SHA-256。五份 Q-VLA 共用生成的 `bundles/shared/qwen/`（约 11.4 MB），后续可以离线复用。若已从发布包取得这四个文件，命令只校验本地文件。无需下载 Qwen 基座或 T5。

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

五份 W-WAM 共用冻结的 VAE 和 UMT5。首次下载到空的 `weights/wan/` 即可。下面使用评测所用的 [DiffSynth 原生格式 BF16 文件](https://modelscope.cn/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors)和 [UMT5 分词器](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)，共约 12.8 GB。训练后的 Wan 视频骨干已在权重中。激活模型环境后即可使用 `hf` 命令。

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

已有 `local/paths.yaml` 时，确认 `vae` 指向上面下载的文件，`umt5` 指向包含 `text_encoder/` 和 `tokenizer/` 的目录。`verify --paths` 还会比对 VAE、UMT5 和分词器的 SHA-256。兼容方案为原生 `Wan2.2_VAE.pth` 和同一分词器仓库中的五个 `text_encoder` 分片。不要把两套编码器放在同一目录。做对照实验时用同一版外部文件，在客户端和服务端共用的协议中固定 `text_device`。

```bash
MODEL=libero-w-wam-standard-e10
hf download ipplab/WAM-vs-VLA --include "$MODEL/**" --local-dir bundles
RUN="bundles/$MODEL"
compare verify --checkpoint "$RUN" --paths local/paths.yaml
compare predict --checkpoint "$RUN" --paths local/paths.yaml --protocol configs/eval/libero-plus.yaml
compare serve --checkpoint "$RUN" --paths local/paths.yaml --protocol configs/eval/libero-plus.yaml
```

## 检查动作并完成一轮仿真

下载后执行一次 `verify`，它逐个读取并核对发布文件的 SHA-256。`predict` 默认使用固定合成观测，检查动作是否有限。LIBERO 和 RoboCasa 返回 `[32, 7]`，RoboTwin 返回 `[32, 14]`。使用 `--input obs.npz --output actions.npy` 可复测真实观测。NPZ 需要仿真客户端拼好的 HWC RGB 图像 `canvas`、未归一化的一维 `state` 和标量 Unicode 指令 `instruction`。请保留客户端的像素格式。LIBERO 和 RoboTwin 使用 [0, 255] 范围的 `uint8`，RoboCasa 使用 [0, 1] 范围的 `float32`。输出已经反归一化，尚未做仿真器的夹爪转换。

保持 `serve` 运行。在另一终端按[仿真环境说明](../simulation/README.md)安装并选择对应模拟器，使用同一份协议。先试一轮检查闭环，再给全量评测指定新的输出文件。

```bash
python simulation/evaluate.py configs/eval/libero-plus.yaml --output results/check.jsonl --limit 1
```

**自己训练的模型**　把 `--checkpoint runs/<run>/bf16/<step> --paths local/paths.yaml` 传给 `predict` 或 `serve`，使用同一版代码。训练导出省去发布包的逐文件校验清单。单独一个 Orbax 参数目录缺少动作统计和模型配置。
