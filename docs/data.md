# Demonstrations and assets

Both models consume the same ordered episodes. Perform source-specific decoding and synchronization **before** packing. The loader works with local directories or a mounted filesystem. For multiple hosts, mount the same data snapshot at each host and use a shared run directory.

## From source files to episodes

The input to `compare prepare` is a UTF-8 JSON Lines file with one record per episode. The `npz` field is relative to the index. A LIBERO example follows.

```json
{"id":"fastwam-ee018b997c43-twp4-jpeg-q95-444-v1:goal:000000","suite":"goal","task":"goal/00","episode_index":0,"instruction":"open the middle drawer of the cabinet","npz":"goal/episode_000000.npz"}
```

The ID prefix records the source dataset version. Keep the original episode IDs for reproducible sampling across both policies.

The example illustrates the schema. Read the actual instruction, task and index from the same demonstration as its images and actions. The task string identifies a task across episodes. Use a stable string ID for TWP4. RoboTwin uses a nonnegative integer ID below one million. Episode indices must fit in an unsigned 32-bit integer. The standard LIBERO suite names are `spatial`, `object`, `goal`, `long`. Preserve the orientation and color order of the training images. Keep each camera separate. Supply RGB uint8 arrays of shape `[T,H,W,3]` in the NPZ. Do not include Python objects.

| Dataset | Camera array keys | Numeric arrays | Training target at window start t |
| --- | --- | --- | --- |
| LIBERO and Plus | main, wrist | state [T,8], action [T,7], timestamp [T] | Delta end-effector action at t |
| RoboCasa | wrist, left, right | state [T,9], action [T,7], timestamp [T] | Delta end-effector action at t |
| Franka | main, wrist | state [T,8], action [T,8], timestamp [T] | Absolute joint command at t, binary grasp |
| RoboTwin | head, left_wrist, right_wrist | qpos [T,14] | Joint positions at t+1 |

Use finite float32 vectors and timestamps in seconds. LIBERO state concatenates EEF position, axis-angle orientation and both finger positions. RoboCasa uses the DreamFree order of both finger positions, EEF position and XYZW quaternion. Franka uses measured arm joints and gripper width in metres. Its action has seven commanded joint positions followed by 0 for open or 1 for grasp. Keep the original gripper convention for each dataset.

There is one transition per row in TWP4 and T−1 transitions in a TWP3 episode. Omit terminal observations with no aligned action before packing TWP4. Match each image to its source transition before removing terminal rows. The packer accepts aligned images and encodes JPEG at quality 95 with 4:4:4 sampling. It does not decode arbitrary LeRobot videos, HDF5 exports or raw camera streams. The frame filter, decoder and alignment used to produce NPZ files affect reproducibility.

## Source-specific preprocessing

These column mappings apply to the pinned releases. All column indices below are zero-based. Perform the conversions before writing the input NPZ.

| Source | Image and action processing |
| --- | --- |
| LIBERO | Use the `image` and `wrist_image` streams under `observation.images`. Preserve native orientation, 512×512 frames and gripper values (0 closed, 1 open). |
| Plus | Use `front` and `wrist` under `observation.images`. Preserve native orientation and 256×256 resolution. Convert the last action coordinate using `(1 - g) / 2`. Keep the eight state coordinates in order. |
| Kitchen-24 human | For each HDF5 `data/demo_N`, use the `task_description` attribute, `robot_states`, and `actions[:, :7]`. Under `obs`, read `robot0_eye_in_hand_rgb`, `robot0_agentview_left_rgb`, and `robot0_agentview_right_rgb` as wrist, left and right. Keep the processed source transitions. |
| Kitchen-24 generated | Use `wrist_view`, `left_view` and `right_view` under `observation.images`. Select state columns `[21,22,7,8,9,13,14,15,16]` from the 53-D vector. Verify that action columns 0–4 are inactive. Take columns 5–11 inclusive and map binary gripper close to `2*g - 1`. Match every retained frame to its Parquet timestamp at 20 Hz. The audited streams had zero or ten extra trailing frames. Discard only unmatched trailing frames. |

The human release has already been filtered. Its nominal 20 Hz does not recover the elapsed time of discarded frames. Both families train on row indices after alignment. In the generated data, dropping ten frames unconditionally would truncate some episodes. Use the timestamp check for every camera. For a custom release confirm the state ordering, gripper sign and camera roles independently.

## Training pools

- [LIBERO-fastwam](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91) provides the base episodes. The [Plus training release](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot/tree/22c57433fef692b5b9ecc0795344daac7fa867a5) supplies `env`, `camera_pose` and `sensor_noise`. The additions are respectively 4, 8 or 17 per task **per category**. This training label `env` is not a separate annotation for each evaluation perturbation.
- Kitchen-24 uses [Cosmos Policy human demonstrations](https://huggingface.co/datasets/nvidia/RoboCasa-Cosmos-Policy/tree/ac2507f51f0ea090fd10f7780947f6941dbbf1c7) and [MimicGen demonstrations](https://huggingface.co/datasets/kimtaey/robocasa_mg_gr00t_300/tree/031d34da057fd2e8ab8b5034491c6311fa09c7ce). Keep the two sources identifiable. Human IDs use `Task/demo_N`. Generated IDs use `mimicgen-031d34da057f/Task/episode_NNNNNN`. Check the instruction at the episode level when consolidating task tables.
- [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) uses 50 tasks with 2,500 Clean and 25,000 Randomized episodes. The [public LeRobot release](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam/tree/aac262c35d02cc71b2f6ef670bd65fd9f2bb2547) offers the same total counts. Check task metadata and decoding before comparing it to a TWP3 snapshot. Store the first training instruction (seen[0]) in `instruction`. Keep evaluation instructions out of that field.
- Franka is an external real-robot dataset. No demonstration files or robot control drivers are included.

### Reconstructing the candidate pools

Use a complete base index and a separate candidate index. Keep source IDs stable even when an episode is discarded. Selection uses the ID string itself, so renumbering episodes can change the pool even if all arrays are unchanged. The following records illustrate the two extra-index formats.

```jsonl
{"id":"libero-plus-22c57433fef6-twp4-jpeg-q95-444-v1:000000","episode_index":0,"suite":"long","task":"long/07","category":"env","instruction":"put the white mug on the left plate and put the yellow and white mug on the right plate","npz":"plus/000000.npz"}
{"id":"mimicgen-031d34da057f/TurnOnStove/episode_000000","episode_index":0,"task":"TurnOnStove","instruction":"turn on the front right burner of the stove","npz":"mg/000000.npz"}
```

For Plus, join the [episode categories](https://huggingface.co/datasets/katsukiono/libero-plus-episode-categories/tree/64d4c3244865528f8842e4a2ccc3e7a12fc51530) to source metadata on the global episode index. Verify suite, task string and frame count before using the label. Preserve the same task keys as in LIBERO. The packer requires these labels as input and does not infer them from pixels. For the linked MimicGen snapshot, take the natural-language instruction from the episode's first task entry and the task name from its second entry. Check this mapping at episode level before assembling the index. A global task number alone can map to conflicting instructions across source files. Verify that each camera has a frame for each retained command. Resolve missing frames during source alignment.

[Selection code](../src/comparison/data/selection.py) ranks candidates within each group by the SHA-256 bytes of compact JSON (Python `json.dumps(parts, separators=(",", ":")).encode()`). Use the following lists for `parts`.

| Pool | Contents | Quota per group |
| --- | --- | --- |
| Plus | `[seed, "libero-plus-task-category-v1", task, category, id]` | 4, 8 or 17 |
| MimicGen | `[seed, "mg-subset-v1", task, id]` | 50, 150 or 200 |

The default seed is 42. The lowest ranks win. A short group raises an error. Original LIBERO uses suite order spatial, object, goal, long and the source index within each suite. For augmented LIBERO, sort the base by suite name and episode index, then append ranked groups in task and category order. Kitchen-24 sorts the human and selected generated episodes separately by source index and places the human set first. RoboTwin sorts integer IDs. These ordering conventions affect the mapping from a shuffled window number to a specific episode.

## Prepare once

```bash
compare prepare rc100-w-wam-standard-e10 --paths local/paths.yaml \
  --index inputs/human.jsonl --extra-index inputs/mimicgen.jsonl
compare cache-text rc100-w-wam-standard-e10 --paths local/paths.yaml
compare check rc100-w-wam-standard-e10 --paths local/paths.yaml
compare check rc100-q-vla-m30-e10 --paths local/paths.yaml
```

Use `--extra-index` exactly when the data template has a `mix` section. To use a custom template, pass `--dataset-config local/data.yaml` to `prepare`. For example, to limit the experiment to specific tasks before mixing, set `tasks` to a list of task keys. For a custom pool with no augmentation remove `mix` and use `normalization_scope: train` in a TWP4 template. The output directory must be new. Preserve the generated dataset YAML together with its files. Subsequent training and evaluation read it automatically. For runs of different durations prepare the longest schedule with the same seed and global batch.

| Output under `data_root/<dataset>/` | Use |
| --- | --- |
| `training_data/spec.json` | Camera order and array layout |
| `training_data/manifest.jsonl`, `episodes/*.twp`, `tasks.json` | TWP4 manifest, payload and task texts |
| `training_data/MANIFEST.json`, `episode_*.twp` | RoboTwin TWP3 manifest and payload |
| `normalization.json` | Per-coordinate statistics and split provenance |
| `epoch_orders.json` | SHA-256 of each little-endian int64 permutation |
| `dataset.yaml` | Recipe inputs for a newly prepared snapshot |
| `text/` | W-WAM training embeddings, prompts, masks and row index |

`cache-text` reads unique training instructions and computes UMT5-XXL in BF16 using the [prompt template](../src/w_wam/data/text.py). It stores FP16 rows in `emb.f16` to match the training reader, with masks in `mask.u8`. Padded positions are zeroed before making the full context visible. TWP3 uses `rows.i32` indexed by integer episode ID. Provide one instruction per TWP3 episode in `MANIFEST.json`. `check` and `train` can also build the text table. Both readers validate the manifest, prompt mapping and recorded checksums and memory-map the embeddings and masks. W-WAM evaluation encodes each current instruction in BF16. In-process reuse is opt-in with `text_cache: per_prompt`. Q-VLA uses its own tokenizer and vision processor in both paths.

## Sampling and geometry

Training traverses a CPU PyTorch permutation of the full training window pool at seed `train.seed + zero_based_epoch`. Each process takes a disjoint slice of the same global batch. Microbatches partition it further. A partial final batch pads with zero-weight slots. Valid-window counts determine the gradient denominator. A trajectory near the end of its recording uses a repeated final image and masked action padding. Each LIBERO recipe uses the entire selected pool. Kitchen-24 reserves 1% by task with integer rounding. Splits can change across pool sizes. A held-out split excludes windows from optimization even when no validation loss is logged.

The W-WAM observation offsets are 0, 4, …, 32. Q-VLA uses the current observation. LIBERO concatenates two 224×224 views horizontally. Kitchen-24 uses a 352×352 canvas with a 176×352 wrist strip on top and two 176×176 side views below (height × width). RoboTwin uses a 384×320 canvas. Training and deployment resize paths follow the individual benchmarks. See the [data recipes](../configs/data) for normalization, frame offsets and padding coordinates.

## Split and normalization scope

For a fraction *f*, the training side contains `floor(N × (1−f))` episodes in the group. RoboCasa and Franka group by task. RoboTwin applies the cut to the full pool. LIBERO and its extensions use all selected episodes. The split seed, subset seed and epoch seed have separate roles. Training windows never come from held-out trajectories.

| Dataset | Statistics fitted on | Validation |
| --- | --- | --- |
| LIBERO | Base min/max | Disabled |
| Plus | Original LIBERO min/max, excluding the additions | Disabled |
| Kitchen-24 | Training z-scores after splitting | Every held-out window |
| RoboTwin | Historical z-scores on all trajectories, including held-out ones | 64 windows per task |
| Franka | Training z-scores after splitting | 64 windows per task |

For strict separation of RoboTwin statistics, set `normalization_scope: train` before preparation and identify this change in the comparison. A sampled validation panel requires enough held-out windows for each task. On a small custom pool, lower `validation.samples_per_task` or set `validation.full_dataset: true` in the training recipe. If there is no holdout, keep validation disabled. Check the recorded IDs in `normalization.json` and `split.json` and the positions in `validation.json` when validation runs. Matching counts alone cannot establish identical decoded pixels or commands.
