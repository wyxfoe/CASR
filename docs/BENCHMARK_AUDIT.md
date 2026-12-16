# CASR benchmark audit

> **Local snapshot update, 2026-12-15.** The review below records release metadata and
> earlier priorities. The downloaded real Xense USB copy has 300 Parquet files and zero
> MP4s. Its video paths cannot currently support the proposed retrieval experiment.
> Real GelSight mini USB and gear have both commands and video files. Verify decoding
> and control alignment before use. See the [local inventory](DATASETS.md).

The best first closed-loop candidate is **TacMind GSmini Precision 04**. Its release documents pre-action observations and joint targets, and its official evaluator consumes physical joint targets. **OpenViTac real Xense USB** is the first real-data candidate. It records seven controller commands and needs a separate action head. **OpenViTac simulation Xense USB** declares no action column in the released schema. **tactile-bench** documents measured joint state and expert phases and does not list command labels. Keep both in observation analysis until physical file headers have been checked.

## Evidence and scope

CASR currently uses 218 real episodes for one task, sampled at 30 Hz with a 174/22/22 episode split. Its action targets are absolute 8-D, with `action[t+1:t+17]` conditioned on history through row `t`. The current policy normalizer expands 15 raw proprio channels to 16 using sine and cosine for yaw. The policy tokenizer pools a single-channel 224×128 tactile frame to 28×16 per finger. See `tacloop/data.py:14–16,146–160`, `tacloop/normalization.py:7–20`, and `scripts/train_policy.py:44–86` in this checkout. The baseline data facts come from the project brief.

Official implementation lines below refer to OpenViTac commit `1bf4d29a91eb52406919f4f6cd1e54e4e379e441` and TacMind commit `c32136505ccd13ff919e7bb9623d27617e1466b2`. Hugging Face line numbers refer to the rendered source views. GitHub HTTPS clones could not connect from the shell, so the code was read via the GitHub connector. Hub metadata was read in browser file views after `hf_hub_download` failed to connect. No benchmark payload, tar shard, or video was downloaded. Physical Parquet and HDF5 headers are **not verified**.

## OpenViTac

### Hugging Face LeRobot release

| Xense directory | Declared version and rate | Declared supervision and use |
| --- | --- | --- |
| `Real_world/Xense/insert_USB` | v2.1, 30 Hz | 7-D controller commands for native-space BC. Use withdrawal, alignment and insertion phases for retrieval analysis. [info.json](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/insert_USB/meta/info.json) |
| `Real_world/Xense/gear_assembly` | v2.1, 30 Hz | Same action schema. BC plus engagement and rotation analysis. [info.json](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/gear_assembly/meta/info.json) |
| `Real_world/Xense/insert_block_v1` | v2.1, 30 Hz | Same action schema. BC plus alignment and insertion analysis. [info.json](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/insert_block_v1/meta/info.json) |
| `Simulation/Xense/insert_USB` | v2.1, 60 Hz nominal | No action feature in `meta/info.json`. `meta/dataset_metadata.json` has `"action": null`. Use vision, touch and measured-state trajectories for analysis. The physical Parquet column check is **not verified**. [info.json](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Simulation/Xense/insert_USB/meta/info.json) · [dataset_metadata.json](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Simulation/Xense/insert_USB/meta/dataset_metadata.json) · [Task README](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Simulation/Xense/insert_USB/README.md) |

The four Hub task directories were listed. The browsed real-task snapshots show `data`, `meta` and `README.md`. Their video path patterns are declared in `info.json`, but the directory listings omit `videos/`. Real-task MP4 availability is **not verified**, so visuo-tactile BC is conditional on local access to the synchronized videos from the separate download. The simulation listing shows `videos/`. Its conversion manifest records source-step exceptions, so its 60 Hz frame clock can differ from the original physics-step spacing. [Real Xense directory](https://huggingface.co/datasets/FVL-Lab/OpenViTac/tree/main/Real_world/Xense) · [Real USB task directory](https://huggingface.co/datasets/FVL-Lab/OpenViTac/tree/main/Real_world/Xense/insert_USB) · [Simulation USB task directory](https://huggingface.co/datasets/FVL-Lab/OpenViTac/tree/main/Simulation/Xense/insert_USB) · [Simulation conversion manifest](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Simulation/Xense/insert_USB/meta/conversion_manifest.jsonl)

| Per-step feature | Real Xense, all three task manifests | Simulation Xense USB manifest |
| --- | --- | --- |
| `observation.state`, `observation.joint_position` | `float32[8]` and `float32[7]` | `float32[8]` and `float32[7]` |
| `observation.eef_pose_quaternion`, `observation.eef_pose_rotvec`, `observation.eef_rotation_matrix` | `float32[7]` (XYZ + XYZW), `float32[6]` (XYZ + absolute rotvec), `float32[9]` (row-major) | Same declared sizes and ordering, EEF in simulation world coordinates |
| `observation.gripper` | `float32[1]` measured opening | `float32[1]` measured opening fraction. `observation.robotiq_joint_position float32[8]` and `observation.gripper_joint_angle float32[1]` also present |
| `action` | `float32[7]` | Absent in manifest |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index` | Declared `float32[1]` for timestamp and `int64[1]` for each index | Same declarations. Timestamp uses `frame_index / 60` |
| `observation.images.{head,wrist}` | Video feature HWC `(480,640,3)`, AV1 | Video feature HWC `(270,480,3)`, H.264 |
| `observation.images.{tactile_left,tactile_right}` | Video feature HWC `(224,224,3)`, AV1, resized Xense Rectify | Video feature HWC `(700,400,3)`, H.264, marker RGB. `observation.images.{tactile_left_rgb,tactile_right_rgb}` add plain RGB at the same shape |

The real feature definitions are at rendered `meta/info.json:111–355` for USB and `:104–348` for gear and block. Simulation `meta/info.json:105–405` gives the full feature list. Features are frame-aligned. Each episode has one Parquet file and one MP4 per stream. The episode index records its length and task. Simulation `meta/dataset_metadata.json:181–188` explicitly lists omitted tactile depth, indentation, marker coordinates and tactile pose. Real Xense source frames were resized at collection to a square without preserving aspect ratio, and native Rectify frames are unavailable in that source. [Real USB info](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/insert_USB/meta/info.json) · [Gear info](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/gear_assembly/meta/info.json) · [Block info](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/insert_block_v1/meta/info.json) · [Simulation info](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Simulation/Xense/insert_USB/meta/info.json) · [Real USB README](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/insert_USB/README.md)

The first six real command fields are controller-space delta translation and delta rotation vector. The seventh is the commanded absolute Robotiq target, copied from `states.npz["action"]`. Measured gripper opening comes from `states.npz["gripper_q"]`. Exact real-command reference frame, gripper units/endpoints, and pre-/post-command alignment are **not verified**. The block task documents exclusion of source episode `000055` because its action array was empty despite measured motion. In simulation the measured Robotiq feature is `1 - mean(joint[7], joint[8]) / (pi/4)` with angles in radians and 0 closed, 1 open. It cannot serve as the commanded gripper scalar. [Real USB dataset_metadata.json, rendered lines 124–144](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/insert_USB/meta/dataset_metadata.json) · [Block README, rendered lines 119–137](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Real_world/Xense/insert_block_v1/README.md) · [Simulation dataset_metadata.json, rendered lines 111–124](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Simulation/Xense/insert_USB/meta/dataset_metadata.json)

### Current implementation and action decoding

- `packages/data/src/openvitac_data/hdf5.py:248–293,317–414` writes episode-level `schema_version=2`, `task_id`, `sim_dt` (µs), `seed`, `instruction`, `outcome`, `episode_id`, `image_encoding` attributes and `meta/{joint_names,action,cameras,tactile,randomization}`. Frame arrays are `step` and `timestamp_us` (`int64[T]`), and `embodiment/{joint,joint_vel,action,state,ee}` (`float32[T,J]`, `[T,J]`, `[T,A]`, `[T,8]`, `[T,7]`). `ee` is XYZ plus WXYZ. Camera `observation/<role>/rgb` and tactile `rgb`, `marker_rgb`, `gel_particle`, `force_field_img` are declared variable-length `uint8` JPEG streams, one byte vector per frame. Tactile depth and force-field arrays have shapes `[T,H,W]` and `[T,Hf,Wf,3]` and dtype `float32`. Optional tactile and actor poses are `float32[T,7]`. Declared stream choices depend on the sensor. [HDF5 writer](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/data/src/openvitac_data/hdf5.py#L248-L414) · [Period and pose ordering, runner lines 297–303,355–364](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/cli/src/openvitac_cli/runner.py)
- The HDF5 reader casts the stored command to `float32`, with `self._require_ds("embodiment/action")[i]` as the input to `np.asarray`. The collection runner labels action `abs_joint_pos` with the articulation's joint names, takes `obs.raw.action`, and records the observation **after** `env.step(action)` at the configured save interval. The live canonical 8-D joint input is seven arm position targets plus one scalar gripper joint target. Panda's configuration opens at `0.039` and closes at `0.0` (finger position in metres). The Robotiq preset opens at `0.0` and closes at `0.8203047484` (joint angle in radians). Full-articulation input uses the arm targets and the mean of the resolved gripper target joints, then clips the scalar to the configured range. These are the current simulator coordinates. [Reader lines 657–671](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/data/src/openvitac_data/hdf5.py#L657-L671) · [Runner lines 282–305, 355–364, 584–606](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/cli/src/openvitac_cli/runner.py) · [Joint target decoder lines 1719–1742](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/sim/src/openvitac_sim/scene.py#L1719-L1742) · [Gripper presets lines 106–125](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/spec/src/openvitac_spec/embodiment.py#L106-L125)
- Exact relative-joint WebSocket decode at `packages/cli/src/openvitac_cli/policy.py:405–419` is `actions[:, :7] = actions[:, :7] + obs.state[:7]`. This uses the generating observation for all slots and preserves the absolute gripper entry. The separate example `examples/training/openpi_runtime/examples/UniVTAC/convert_sim_to_lerobot.py:770–804` synthesizes action targets from later recorded state, for example `return state8[indices], make_state_targets(state8, indices, target_offset)`. Mark that path as measured-trajectory imitation if used. A release loader for the real hardware controller was **not verified**. [WebSocket decoder](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/cli/src/openvitac_cli/policy.py#L397-L429) · [Example converter](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/examples/training/openpi_runtime/examples/UniVTAC/convert_sim_to_lerobot.py#L770-L804)
- Closed-loop entry point is `uv run openvitac eval insert_USB --policy module.path:attr --embodiment franka_robotiq_xense --sensor xense_ws`. `CallablePolicy` loads a function, object or zero-arg class. It dispatches `.act(obs)`, `.step(world)` or `target(obs)`, with optional `.reset(task, obs, world=...)` and `.close()`. A Python policy emits one target per invocation. A WebSocket server returns finite `actions` of shape `(H,8)` and the client consumes the configured prefix and repeat count. `env.step` also accepts a Cartesian action object (`ee_pos`, `ee_quat`, `gripper_qpos`) as absolute targets. Default physics and Python control tick are 120 Hz. Default recording is every two ticks, or 60 Hz. Match policy cadence explicitly at rollout. [eval.py lines 22–57 and 86–111](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/cli/src/openvitac_cli/commands/eval.py#L22-L57) · [Callable lines 98–149](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/cli/src/openvitac_cli/policy.py#L98-L149) · [Env step lines 343–374](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/sim/src/openvitac_sim/env.py#L343-L374)
- Current pins are Python `>=3.12,<3.13`, Isaac Sim `6.1.0.0`, Isaac Lab `3.0.0rc1` and `pyuipc==0.0.29` on Linux x86-64. The runtime pins used to generate the Hugging Face simulation release are **not verified**. [Simulation package lines 5–10](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/sim/pyproject.toml#L5-L10) · [Tactile package lines 5–11](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/packages/tactile/pyproject.toml#L5-L11)

## TacMind GSmini

| Release path | Documented use | Retrieval contrast to test |
| --- | --- | --- |
| `releases/gsmini/hdf5/precision/04` | BC on pre-action observations and decoded joint targets. Static three-prong plug into socket. | Compare attention to visible socket alignment before first contact and under plug or wrist occlusion. [Release README](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/blob/main/releases/gsmini/hdf5/precision/04/README.md) |
| `releases/gsmini/hdf5/dynamic/00` | Same documented BC contract. Held three-prong plug into a moving socket on a conveyor. | Check whether touch changes which recent socket observations are useful during recovery. Conveyor motion makes time alignment especially important. [Release README](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/blob/main/releases/gsmini/hdf5/dynamic/00/README.md) |

Both directories list `README.md`, `collection.json`, `SHA256SUMS` and ten tar shards. The manifests list episode file, seed, frame count, checksum, bytes and shard for each episode. The Hub `docs/` listing contains `media/` and no format Markdown file at that level. The format was read from the task READMEs and official writer/loader. Neither `collection.json` states the actual affine constants per episode. Reading those constants and validating the schema of the extracted HDF5 files are **not verified**. [Precision manifest](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/blob/main/releases/gsmini/hdf5/precision/04/collection.json) · [Dynamic manifest](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/blob/main/releases/gsmini/hdf5/dynamic/00/collection.json) · [Hub docs listing](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/tree/main/docs)

| HDF5 contract | Code-backed meaning |
| --- | --- |
| `/data` attributes | `env_args` JSON, `total`, `recorded_at`, and installed simulator versions when available. `env_args` includes `format=tacmind.recording.v2`, task and suite, camera configuration, `control_dt`, `physics_dt`, `joint_action`, `gripper_action` and task definition. |
| `/data/demo_0` attributes | `num_samples`, `seed`, `success`, one demo per file. |
| `/data/demo_0/actions` | `[T,8]` native controller rows. Loader casts to `float32` and decodes seven affine arm inputs plus one continuous gripper input. Raw stored numeric dtype in the two release shards is **not verified**. |
| `/data/demo_0/obs/{joint_pos,joint_vel}` | `[T,9]` Panda arm and two finger joint values. Writer stores tensor dtype. LeRobot converter emits `float32[9]` state from `joint_pos`. Raw stored dtypes are **not verified**. |
| `/data/demo_0/obs/{agentview,wristview,gsmini_left,gsmini_right}` | H.264 groups, with `encoded uint8[B]` and `index int64[Nblocks,4]` (`first_frame`, frame count, byte offset, byte count), plus RGB format, shape and frame count attributes. Native decoded frames are HWC `uint8` RGB. Both release READMEs document 448×448 vision and lossless RGB. Camera resolution is stored per view, and repository defaults differ by view. Code's default tactile geometry is `(240,320,3)`. |
| `/data/demo_0/obs/gsmini_{left,right}_marker_motion` and contact fields | Separate marker coordinates in pixels, initial/current order. Per-row gel/case normal-force fields store per-pad XYZ and optional histories, plus gel target tangent XYZ and `gsmini_contact_time` history (`float64`). Writer records optional task-specific observations. Exact marker tensor shape and released contact dtypes are **not verified**. |

The recorder captures observation and command on the same **pre-action** boundary. Nominal control rate is 20 Hz over 100 Hz physics (decimation 5). Per episode `control_dt` sets the rate. Images are stored in indexed blocks of up to 128 frames and read by bounded slices. The official conversion uses LeRobot 0.4.4 and emits a `float32[8]` `action` of physical arm targets plus the continuous gripper command. [Recorder lines 101–168, 173–193](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/backends/gsmini/recording.py#L101-L193) · [Writer lines 40–93](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/backends/gsmini/episode_writer.py#L40-L93) · [Storage lines 13–27, 60–79, 107–146](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/io/image_storage.py) · [Camera defaults lines 7–25](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/scene/cameras.py#L7-L25) · [20 Hz lines 238–246](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/backends/gsmini/sensors.py#L238-L246) · [Conversion lines 219–237](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/learning/data.py#L219-L237)

The loader in `benchmark/contracts.py:205–211` multiplies each arm coordinate by its recorded scale and adds its offset. It returns the arm targets in radians and preserves the last controller input verbatim.

```python
target = command[..., :len(self.arm_joint_names)] * np.asarray(self.arm_scale, np.float32) + np.asarray(self.arm_offset, np.float32)
return np.concatenate((target, command[..., -1:]), axis=-1)
```

`-1` means closed and `+1` means open. The controller linearly interpolates between the recorded per-finger physical target endpoints, with clipping. Read `env_args.gripper_action.{joint_names,open,closed}` for each recording contract. An 8-D shape match with CASR is insufficient because the last component is a normalized command and the condition is the 9-D measured articulation. `action_offset=0` pairs the pre-action observation with the command in the same row. [Decode and metadata lines 15–27, 49–75, 196–211](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/contracts.py) · [Interpolation lines 32–59](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/backends/gsmini/robot.py#L32-L59)

Closed loop uses `tacmind learning evaluate --checkpoint PATH --episodes 20 --seed-start 10000 --output-dir PATH`. `benchmark/learning/evaluation.py:190–226` calls `runner.reset()` at each seed, reads the runner's declared views (`views`, `needs_observation` and configured tactile views), calls `runner.select_action(observation)`, and sends one finite batch-shaped 8-D physical target to `set_policy_action`. `benchmark/learning/evaluation_policy.py:32–65` builds the observation dict from current joint position and requested RGB/deformation views. `benchmark/learning/evaluation_env.py:19–29` clips physical targets and applies the arm controller inverse mapping. Current CLI loads supported checkpoint runners and has no arbitrary `module:callable` argument. CASR requires a future runner binding that buffers history, generates chunks and presents the expected one-step interface. The per-frame relative arm representation used internally by one runner is documented separately from the evaluator's absolute-target seam. [README lines 173–212](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/README.md#L173-L212) · [Evaluator](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/learning/evaluation.py#L190-L232) · [Policy loader and observations](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/learning/evaluation_policy.py#L32-L166) · [Target application](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/learning/evaluation_env.py#L12-L29)

The documented stack is Python `3.11.16`, Isaac Sim `5.1.0`, Isaac Lab `2.3.2` at `b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8`, CUDA `12.8`, and cuRobo at `78fd485fa82d9b9a063fb4985e371814587e666a`. This GSmini path uses Taxim/FOTS and native contact sensors. The documented simulation dependency list contains no UIPC pin. [README lines 57–135](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/README.md#L57-L135) · [Simulation dependency list](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/config/simulation.txt) · [GSmini sensors](https://github.com/Tacmind-Bench/TacMind/blob/c32136505ccd13ff919e7bb9623d27617e1466b2/benchmark/backends/gsmini/sensors.py#L1-L23)

## tactile-bench

| Task | Documented evidence | Use |
| --- | --- | --- |
| `tb_insert_hdmi` | Grouped translational/yaw misalignment, rim contact and correction, per-frame expert segment IDs | Analysis at the probe, back-off and correction boundary. BC command labels **not verified**. |
| `tb_bottle_stand_up` | Friction groups, peak slip and grip-correction diagnostics, per-frame expert segments | Analysis of slip and when historical bottle-pose evidence may help. BC command labels **not verified**. |
| `grasp_fragile_chip` | Shape families and grasp/lift/release phases | Analysis of tactile contact or force with vision. BC command labels **not verified**. |

`README.md` rendered lines 124–153 document the per-episode `episodes.jsonl` index (`task`, `group`, `seed`, `instruction`, `num_frames`, `duration_s`, `hdf5`, `video`, `metadata`, and task-specific diagnostic fields). The public viewer showed those fields and indexed rows. Raw `episodes.jsonl` bytes are **not verified**. The HDF5 field list includes `step` at the physics tick, JPEG bytes at `observation/{head,wrist}/rgb` and `tactile/{left,right}_tactile/{rgb,rgb_marker}`, depth per pad (`float32[240,320]` in mm), marker positions (`[2,64,2]`, reference/current, pixels), tactile `pose`, `embodiment/joint` (seven arm plus two finger joints), `embodiment/ee` (XYZ + WXYZ), `actor/<name>` poses and `atom/{tag,id}` frame labels. Image HWC dimensions, physical HDF5 storage types, and exact dtypes or time axes beyond the documented fields are **not verified**. Episode instructions come from the index. [Pinned dataset card, rendered lines 124–153](https://huggingface.co/datasets/SKKU-URP-Tactile/tactile-bench/blob/92c190af818dd80732edaafc570435ab0df6609c/README.md)

The field list identifies measured state and motion segments and gives no expert command field. That supports observation analysis and leaves BC pending physical file inspection. The native action representation, gripper command convention, action decoding, and policy callable or evaluation entry point are **not verified**. The card points to `envs/tb_insert_hdmi.py`, `envs/tb_bottle_stand_up.py`, `envs/grasp_fragile_chip.py` and `configs/` on an OpenViTac `tactile-bench` branch. The public branch API returned 404 for that tree and the listed public branches omitted it. The card gives Isaac Sim `4.5`, Isaac Lab `2.1.1`, and UIPC via TacEx. The UIPC/TacEx version and Python version are **not verified**. Recording is 60 Hz, every second 120 Hz physics step. The policy command rate is **not verified**. Preview playback rate is a separate quantity. [Pinned dataset card, rendered lines 124–152](https://huggingface.co/datasets/SKKU-URP-Tactile/tactile-bench/blob/92c190af818dd80732edaafc570435ab0df6609c/README.md) · [OpenViTac public branches](https://github.com/FVL-Repo/OpenViTac/branches)

## Timing and pipeline mismatch

For regular sampling at `f` Hz, 32 observations occupy 32 ticks (`32/f`). Their first-to-last span is `31/f`, which is `history_duration` in the adapter. A 16-action chunk covers `16/f` seconds. The last target row is `(action_offset + 15)/f` seconds after the decision row. This separates chunk duration from action-row alignment.

| Rate | 32 ticks | History first to last | 16 control ticks | Scoped use |
| --- | ---: | ---: | ---: | --- |
| 30 Hz | 1.067 s | 1.033 s | 0.533 s | Current CASR and OpenViTac real Xense |
| 20 Hz | 1.600 s | 1.550 s | 0.800 s | TacMind native control |
| 60 Hz | 0.533 s | 0.517 s | 0.267 s | OpenViTac simulation and tactile-bench frame clocks. Chunk column is a time comparison |

The real OpenViTac mismatch is both dimensional and geometric, with a 7-D differential EEF command and absolute gripper target. TacMind's decoded arm is absolute, with a different gripper channel, condition width and action alignment. The two 60 Hz analysis datasets lack verified command labels. Keep separate heads and normalization fits per task/profile. Compare tactile sensor representations only after documenting the RGB/marker input, resize, and rest fit for each sensor. The same 32/16 tensor lengths have different physical meanings at each rate.

## Task ranking for the retrieval hypothesis

1. **TacMind Precision 04.** First primary experiment. Static socket geometry enables a specific annotated visual region and matched first-contact comparisons. Verified pre-action alignment and an official rollout path reduce confounds.
2. **TacMind Dynamic 00.** Second primary experiment. The moving socket can make the age of useful visual evidence measurable. It adds time alignment and conveyor-state confounds, so establish the static case first.
3. **OpenViTac real Xense USB.** First real-data candidate at CASR's current rate, with a comparable sensor family and a small alignment target. Verify contact labels, control timing and 7-D command semantics before deployment.
4. **tactile-bench HDMI.** Strong analysis control because the groups and expert stages define explicit contact and directional corrections. An expert may use privileged simulator state, and per-frame expert action commands are **not verified**.
5. **OpenViTac real Xense gear.** A complementary real task where engagement and alignment can make different views useful. Contact phase/engagement labels are **not verified** and must be established before scoring retrieval.
6. **OpenViTac real Xense block.** Useful simpler geometric insertion control. Vision may already locate the opening accurately enough that touch changes the correction magnitude with little change in which visual evidence helps.
7. **OpenViTac simulation Xense USB.** Useful to study marker/plain RGB and simulated-to-real observation shifts. The release schema omits commands and the recorded time grid has source-step exceptions.
8. **tactile-bench bottle and chip.** Useful slip and grip controls. A policy can plausibly react to touch without re-reading past vision, which makes these weaker primary tests of visual retrieval.

## Reproduce the checks

```bash
mkdir -p work/bench/{repos,meta}
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/FVL-Repo/OpenViTac work/bench/repos/OpenViTac
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/Tacmind-Bench/TacMind work/bench/repos/TacMind
git -C work/bench/repos/OpenViTac log -1 --format=%H
git -C work/bench/repos/TacMind log -1 --format=%H
rg -n 'embodiment/action|abs_joint_pos|relative_joint|record_every' work/bench/repos/OpenViTac/packages
rg -n 'target_action|arm_scale|arm_offset|pre-action|select_action' work/bench/repos/TacMind/benchmark

python scripts/inspect_dataset.py hf-metadata FVL-Lab/OpenViTac
python scripts/inspect_dataset.py hf-metadata JiaxinShi/TacMind-Bench
python scripts/inspect_dataset.py hf-metadata SKKU-URP-Tactile/tactile-bench
```

The metadata command prints the exact Hub revision and file listings, then uses `huggingface_hub.hf_hub_download` for individual metadata files under 1 MB. Direct network access in this session blocked the two clones and `hf_hub_download` of `Simulation/Xense/insert_USB/meta/info.json`. The browser reads above did not populate `work/bench/meta/`. To settle physical column presence, point the same CLI at the files fetched by the separate shard download. The schema mode opens local files read-only and prints only file schema and attributes.

```bash
python scripts/inspect_dataset.py schema "$OPENVITAC_ROOT"/Simulation/Xense/insert_USB/data/chunk-000/episode_000000.parquet
python scripts/inspect_dataset.py schema "$TACMIND_PRECISION_ROOT"/episodes/precision4_seed20000.hdf5
python scripts/inspect_dataset.py schema "$TACTILE_BENCH_ROOT"/tb_insert_hdmi/aligned/hdf5/0.hdf5
```

For a release-wide claim, check the Parquet schemas across all simulation USB episodes and the HDF5 schemas across the tactile-bench tasks and condition groups from the index. If an apparent command field is present, verify controller provenance and row alignment before calling it an expert label. Repeat the TacMind HDF5 check for Dynamic 00 using a local path listed in its manifest.

## Verified against source (not from the dataset card)

`benchmark/contracts.py`, read directly:

    ACTION_REPRESENTATION = "absolute target joint positions; continuous gripper"
    GRIPPER_REPRESENTATION = "continuous [-1, 1]; -1 closed, +1 open"
    COMMAND_REPRESENTATION = "affine controller commands; continuous gripper"
    ARM_JOINT_NAMES = panda_joint1..7
    FINGER_JOINT_NAMES = panda_finger_joint1, panda_finger_joint2
    TACTILE_CAMERAS = gsmini_left, gsmini_right

`read_joint_trajectory` asserts `targets[:, :-1].shape == measured.shape`, where
`measured` is `obs/joint_pos` columns for the arm joints: **one pre-action joint
state per recorded action**. `target_action` decodes
`target = command[:7] * arm_scale + arm_offset` and appends the last command
channel as the gripper.

Consequences for our adapter, all of which differ from the current pipeline:

1. `action[t]` is the target applied *after* observing `t`, so the correct
   `action_offset` is 0, not our current `t+1`.
2. Actions are absolute joint targets, matching our action *type*, but the gripper
   range is [-1, 1] with -1 = closed, while our data uses [0, 1]. The mapping is
   `grip_ours = (1 + grip_theirs) / 2` and must be verified per dataset, not assumed.
3. `joint_pos` is 9-D (7 arm + 2 fingers); our proprio is 8-D state + 6-D pose +
   gripper. These are not interchangeable, so `cond_dim` differs by dataset.
4. `arm_scale` / `arm_offset` are recorded per collection and must be read from the
   contract, never hardcoded.

## Verified HDF5 schema, two TacMind tasks

Both `precision/04` and `dynamic/00` ship ten `episodes-NNN-MMM.tar` per subtask,
each holding ten per-episode HDF5 files. One episode inspected from each:

| dataset key | precision/04 | dynamic/00 |
|---|---|---|
| `data/demo_0/actions` | (191, 8) float32 | (174, 8) float32 |
| `data/demo_0/obs/joint_pos` | (191, 9) float32 | (174, 9) float32 |
| `data/demo_0/obs/agentview/encoded` + `/index` | JPEG stream | JPEG stream |
| `data/demo_0/obs/wristview/encoded` + `/index` | JPEG stream | JPEG stream |
| `data/demo_0/obs/gsmini_left/encoded` | yes | yes |
| `data/demo_0/obs/gsmini_right/encoded` | yes | yes |
| `gsmini_{left,right}_marker_motion` | (T, 2, 99, 2) | (T, 2, 99, 2) |
| `gsmini_case_net_normal_force_w` | (T, 2, 3) | (T, 2, 3) |
| `gsmini_gel_*_force_w`, `gsmini_contact_time` | yes | yes |

The two tasks are schema-identical, so one adapter covers both. Video frames are
stored as a byte stream plus an `(2, 4)` index; the index must be read to slice
frames out of `encoded`, it is not a plain concatenation.

`recog/03` has no tars on disk yet (the download hit a 429 rate limit and stopped).
Do not claim anything about it until it is downloaded and inspected.
