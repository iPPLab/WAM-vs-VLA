# Experiment guide

Use `compare list` to enumerate recipes, `compare show NAME` to see every effective setting and `compare init NAME local` to make an editable copy. The name identifies the training pool, family, ablation and budget. The evaluation protocol is chosen separately so every policy can use the same trials.

## Action expert design

W-WAM adapts the JAX/Flax NNX implementation in [iPPLab/FastWAM-JAX](https://github.com/iPPLab/FastWAM-JAX). It retains video supervision during training and generates only actions at inference. We changed two aspects of the action expert to match Q-VLA. The first row documents the reference JAX implementation. The final two rows restore one feature at a time.

| Policy | Action expert initialization | Separate attention to instruction and state in each action block |
| --- | --- | --- |
| FastWAM-JAX | [Interpolated Wan blocks, random action projections](https://github.com/iPPLab/FastWAM-JAX/blob/54e1ad264eedae85472edda3ddd159557fc46a00/src/fastwam_jax/models/action_dit.py#L40-L42) | [Action context](https://github.com/iPPLab/FastWAM-JAX/blob/54e1ad264eedae85472edda3ddd159557fc46a00/src/fastwam_jax/models/mot.py#L277-L279) enters [cross-attention](https://github.com/iPPLab/FastWAM-JAX/blob/54e1ad264eedae85472edda3ddd159557fc46a00/src/fastwam_jax/models/wan/transformer.py#L358-L362) |
| [W-WAM standard](../configs/train/libero-w-wam-standard-e10.yaml) | Random | Off |
| [Q-VLA M30](../configs/train/libero-q-vla-m30-e10.yaml) | Random | Off |
| [W-WAM +CA](../configs/train/libero-w-wam-ca-e10.yaml) | Random | On |
| [W-WAM Interp](../configs/train/libero-w-wam-interp-e10.yaml) | Interpolated Wan blocks, random action projections | Off |

In standard W-WAM, the Wan video blocks attend to the instruction embeddings and projected robot state. In Q-VLA, the Qwen prefix includes image, instruction and state tokens. In both policies, action queries attend to backbone keys and values together with the action chunk. Each action block retains its timestep modulation, gated residuals and feed-forward network.

The `w-wam` and `q-vla` family keys select the W-WAM and Q-VLA implementations in this repository. The [training defaults](../configs/training.yaml) apply before recipe overrides. Run `compare show libero-w-wam-standard-e10` to inspect the baseline, including `pretrained_random_action` and `cross_attention: false`.

## What varies

| Setting | Implementation |
| --- | --- |
| W-WAM standard | Pretrained Wan video blocks, independently initialized action expert, current-frame keys and values for the action branch. Action and video flow losses have coefficient 1 each. They are reduced within their respective dimensions before weighting. |
| W-WAM without VCT | `video_loss: 0` removes video supervision. The action path still uses Wan. |
| W-WAM joint | `joint: true` gives the expert access to future video tokens. Inference denoises video and actions together. |
| W-WAM +CA | `cross_attention: true` adds a separate context attention path in the action blocks. Wan keeps its own cross-attention in all variants. |
| W-WAM Interp | `pretrained_interpolated_action` initializes compatible expert blocks by interpolating Wan parameters. This recipe leaves CA off. |
| Q-VLA F30 / M30 / L30 | Link 30 blocks starting at zero-based layer 0, 3 or 6 of Qwen3-VL-8B. These are layers 1–30, 4–33 and 7–36 when numbered from one. |

[Expert geometry](../configs/expert.yaml) specifies 30 blocks, width 1024, FFN width 4096, and 24 attention heads of dimension 128. A projection can have a different width from its residual stream. Both baselines randomly initialize the expert, scale the action output weights by 0.1 and set the output bias to zero. The Qwen and Wan prefix paths, positional encodings, and parameter layouts remain backbone-specific. The common [action block](../src/comparison/action.py) calls the policy's projection and rotation functions. [W-WAM](../src/w_wam/models/mot.py) binds a Wan block. [Q-VLA](../src/q_vla/model/action.py) binds Qwen-format weights. The numerical primitives and initialization live in [expert.py](../src/comparison/expert.py) and [initialize.py](../src/comparison/initialize.py).

[Training defaults](../configs/training.yaml) use AdamW, global gradient clipping, BF16 computation, FP32 updates, 5% warmup and cosine decay. The warmup length is `max(1, floor(steps × warmup_ratio))`. Set `epochs: null` to use a fixed update count on custom data. With an epoch budget and a prepared dataset YAML, the update count is recomputed as `epochs × ceil(training_windows / global_batch)`. Preserve the seed, global batch and episode order for paired comparisons. Changing the mesh or accumulation can change floating-point reductions.

### RoboTwin microbatches

All four recipes use a global batch of 1,024. W-WAM and Q-VLA M30 process all 1,024 windows in one forward/backward pass. Q-VLA F30 and L30 accumulate four microbatches of 256. Changing the microbatch size also changes which random keys generate noise and timesteps.

## Recipes

The table gives optimizer updates for the reference training pools. LIBERO suffixes count additional demonstrations per task. Kitchen-24 suffixes denote the nominal total demonstrations per task, including human demonstrations.

| Pool | Windows | Epochs | Batch | Updates | Peak LR | W-WAM | Q-VLA |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| franka | variable | fixed steps | 128 | 30,000 | 2.5e-05 | [standard](../configs/train/franka-w-wam-standard-30k.yaml) | [m30](../configs/train/franka-q-vla-m30-30k.yaml) |
| libero | 277,713 | 10 | 128 | 21,700 | 0.0001 | [ca](../configs/train/libero-w-wam-ca-e10.yaml), [interp](../configs/train/libero-w-wam-interp-e10.yaml), [joint](../configs/train/libero-w-wam-joint-e10.yaml), [standard](../configs/train/libero-w-wam-standard-e10.yaml), [without_vct](../configs/train/libero-w-wam-without_vct-e10.yaml) | [f30](../configs/train/libero-q-vla-f30-e10.yaml), [l30](../configs/train/libero-q-vla-l30-e10.yaml), [m30](../configs/train/libero-q-vla-m30-e10.yaml) |
| libero | 277,713 | 15 | 128 | 32,550 | 0.0001 | — | [m30](../configs/train/libero-q-vla-m30-e15.yaml) |
| plus12 | 358,505 | 10 | 128 | 28,010 | 0.0001 | [ca](../configs/train/plus12-w-wam-ca-e10.yaml), [standard](../configs/train/plus12-w-wam-standard-e10.yaml) | [m30](../configs/train/plus12-q-vla-m30-e10.yaml) |
| plus24 | 438,567 | 10 | 128 | 34,270 | 0.0001 | [joint](../configs/train/plus24-w-wam-joint-e10.yaml), [standard](../configs/train/plus24-w-wam-standard-e10.yaml), [without_vct](../configs/train/plus24-w-wam-without_vct-e10.yaml) | [f30](../configs/train/plus24-q-vla-f30-e10.yaml), [l30](../configs/train/plus24-q-vla-l30-e10.yaml), [m30](../configs/train/plus24-q-vla-m30-e10.yaml) |
| plus24 | 438,567 | 14 | 128 | 47,978 | 0.0001 | [standard](../configs/train/plus24-w-wam-standard-e14.yaml) | [m30](../configs/train/plus24-q-vla-m30-e14.yaml) |
| plus51 | 619,258 | 10 | 128 | 48,380 | 0.0001 | [standard](../configs/train/plus51-w-wam-standard-e10.yaml) | [m30](../configs/train/plus51-q-vla-m30-e10.yaml) |
| plus51 | 619,258 | 5 | 128 | 24,190 | 0.0001 | [standard](../configs/train/plus51-w-wam-standard-e5.yaml) | — |
| rc100 | 650,875 | 10 | 128 | 50,850 | 0.0001 | [joint](../configs/train/rc100-w-wam-joint-e10.yaml), [standard](../configs/train/rc100-w-wam-standard-e10.yaml), [without_vct](../configs/train/rc100-w-wam-without_vct-e10.yaml) | [f30](../configs/train/rc100-q-vla-f30-e10.yaml), [l30](../configs/train/rc100-q-vla-m30-e10.yaml), [m30](../configs/train/rc100-q-vla-m30-e10.yaml) |
| rc200 | 1,336,713 | 5 | 128 | 52,220 | 0.0001 | [standard](../configs/train/rc200-w-wam-standard-e5.yaml) | [l30](../configs/train/rc200-q-vla-l30-e5.yaml), [m30](../configs/train/rc200-q-vla-m30-e5.yaml) |
| rc250 | 1,678,212 | 4 | 128 | 52,448 | 0.0001 | [standard](../configs/train/rc250-w-wam-standard-e4.yaml) | [l30](../configs/train/rc250-q-vla-l30-e4.yaml) |
| rc50 | 311,057 | 20 | 128 | 48,620 | 0.0001 | [joint](../configs/train/rc50-w-wam-joint-e20.yaml), [standard](../configs/train/rc50-w-wam-standard-e20.yaml), [without_vct](../configs/train/rc50-w-wam-without_vct-e20.yaml) | [f30](../configs/train/rc50-q-vla-f30-e20.yaml), [l30](../configs/train/rc50-q-vla-l30-e20.yaml), [m30](../configs/train/rc50-q-vla-m30-e20.yaml) |
| robotwin | 6,013,555 | 5 | 1024 | 29,365 | 0.0001 | [standard](../configs/train/robotwin-w-wam-standard-e5.yaml) | [f30](../configs/train/robotwin-q-vla-f30-e5.yaml), [l30](../configs/train/robotwin-q-vla-l30-e5.yaml), [m30](../configs/train/robotwin-q-vla-m30-e5.yaml) |

## Paired comparisons

Use [seeded episode selection](data.md#reconstructing-the-candidate-pools) before splitting. The LIBERO pools contain 1,712, 2,192, 2,672 and 3,752 episodes. Kitchen-24 contains 1,199, 2,399, 4,799 and 5,999 with 24, 38, 62 and 72 held out respectively. The subsets nest before splitting. For each paired comparison check both runs' `split.json` files, the normalization digest and epoch hashes. Compare policies on the same [simulation protocol](../simulation/README.md) and initial-state files.

[Validation](../src/comparison/validation.py) uses a fixed panel and noise per window. RoboTwin and Franka evaluate every 500 steps. RoboCasa evaluates every 1,000. The three rc50 Q-VLA recipes preserve the earlier global window average. Other enabled recipes average task means. To give every task equal weight across a pair, set the following in both recipes before training.

```yaml
validation:
  aggregation: task_mean
```

Set `validation.enabled` to false to skip validation without modifying the split. LIBERO and Plus have no holdout. Closed-loop success is measured separately from loss.
