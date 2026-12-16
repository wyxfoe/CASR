# CASR benchmark execution plan

**Update after SIM-06.** The [current experimental design](RESEARCH_ROADMAP.md#casr-design)
keeps a direct tactile residual in both arms and compares `parallel` with `hybrid`
on the ordinary FM-DiT. The original A/B/C/D plan below documents the earlier
shared-loop design and the dataset-specific checks. It does not establish an
incremental benefit of tactile query modulation.

## Earlier shared-loop plan

Start with **TacMind GSmini Precision 04** to test whether touch changes which view, region, or time in visual history contributes to a correction. Use **TacMind Dynamic 00** to test whether the effect transfers when the socket moves. For real data, first verify **OpenViTac GelSight mini USB and gear** against their own stream names, image geometry, command conventions and timing. The available real Xense USB copy lacks video, so Xense-specific steps below remain conditional on obtaining synchronized recordings. Use **tactile-bench HDMI** for annotation research if the data become available. See the [local inventory](DATASETS.md) and the earlier [release audit](BENCHMARK_AUDIT.md).

## Experiment matrix

Keep architecture, four shared-weight loops, integrator steps, data budget, train/validation/test episode assignments, seeds and encoder preprocessing paired within each dataset. Keep the existing A/B/C/D naming.

| Arm | Fusion | Video query each loop | Comparison |
| --- | --- | --- | --- |
| A | `vision` | Initial action hidden (`fixed`) | Visual baseline |
| B | `vision` | Current action hidden (`refresh`) | B − A estimates refresh without touch |
| C | `query` | Initial action hidden (`fixed`) | C − A estimates tactile conditioning with a fixed action-side query |
| D | `query` | Current action hidden (`refresh`) | D − B estimates tactile conditioning under refresh, D − C estimates refresh with tactile conditioning |

After the primary comparison, add a `parallel` + `refresh` model to control for a tactile residual. A residual can change the action hidden used by later loops. Use the first loop to test direct tactile entry into the query and report subsequent loops separately. The interaction `(D − C) − (B − A)` tests whether the benefit of refresh is larger with tactile conditioning.

| Condition | What stays paired | What to measure |
| --- | --- | --- |
| Nominal observation | Same episode windows or rollout seeds, history and inference noise | Per-loop camera/time/region attention, native-action error, stages completed and success |
| Tactile exchange | Keep video, proprio and initial action noise fixed. Match the donor by phase, proprio and timestamp relative to contact. Use donors with a different labeled correction where available | First-loop and later-loop attention change, mass on an independently annotated socket/engagement region, and direction/magnitude of predicted control changes |
| Visual evidence removal | Compare contact-relevant camera/time/region tokens to size-matched low-relevance tokens. Leave tactile and proprio fixed. Include a pre-contact control | Whether removing the evidence predicted to be relevant reduces correction accuracy or rollout recovery more than the matched removal |
| Contact-window visual occlusion | Paired seeds and visibility perturbations across arms, with contact onset labeled independently | Goal-stage completion, time to recover, and failure mode. Keep standard TacMind perturbation scores separate from custom contact occlusion |

Use episodes or paired simulator seeds as the inference unit. Report episode-level uncertainty and per-stage coverage. Keep the attention shift and action effects paired. A change in the attention map alone establishes query sensitivity. A paired effect of visual evidence removal on corrective behavior tests whether the retrieved evidence contributed to that behavior. For absolute-joint tasks, compare arm motion against measured joint position and a zero-motion baseline. Keep gripper command metrics separate. For the OpenViTac real delta head, score translation, rotation vector and the absolute gripper separately in verified controller units.

## Execution order

1. **Verify release files on disk.** Run the schema command from the audit. Compare physical Parquet columns to all four OpenViTac manifests, inspect numeric and image headers, and check for command fields in tactile-bench HDF5. For TacMind, verify a Precision 04 and a Dynamic 00 file against their collection metadata. Record joint order, per-episode affine coefficients, gripper endpoints, time base, stream lengths and source hashes. For real Xense USB, check video decoding, frame alignment, controller units and row convention before choosing the action offset. Document any source-step irregularity.
2. **Freeze episode and seed lists.** Split each task at episode level, or use explicit disjoint manifests. For tactile-bench, assign episodes within each condition when measuring within-group effects and reserve whole groups with a separate explicit split for transfer. For TacMind rollout, verify the evaluation seed range against the training, validation and offline test manifests and hold it fixed across arms. Fit per-sensor unloaded templates and normalization only on training episodes. In Dynamic 00, the gripper already holds the plug. Establish unloaded calibration through training episodes that have independently verifiable rest frames, or collect train-only unloaded observations for that sensor profile before fitting. Raw first frames are insufficient evidence of rest.
3. **Run file and controller smoke checks.** Inspect a few windows at the first and last valid decisions. Verify decoded targets against the official TacMind replay logic, then check one rollout using the official evaluator environment and a supported policy checkpoint. When a CASR runner is available, make it reset all histories, convert outputs into the expected native targets and execute the same prefix in every arm. Record smoke success as an integration check.
4. **Train Precision 04 and validate the intervention.** Use a new benchmark training entry point after the active run. Keep a native action head with 8 outputs and a 9-channel state conditioner. Use `action_offset=0`. Run one within-task 32/16 screen to establish the compare protocol. Check that vision-only arms are invariant to tactile intervention and evaluate matched contact windows before opening the test split. Promote the screen to multiple paired seeds for a held-out result.
5. **Run physical-time and task replication.** When comparing with 30 Hz, target about 1.033 s of observation history and 0.533 s per action chunk. At 20 Hz, 22 native observations span 1.05 s and 11 commands cover 0.55 s. At 60 Hz, 63 observations span 1.033 s. Preserve the native control cadence. If the video encoder or tactile tokenizer needs fixed frame slots, time-align the observation history in a separate causal preprocessing step or explicitly configure the token geometry. Store the actual observation span, control frequency, prefix duration, and last target time in experiment records. Repeat on Dynamic 00, then run real USB with a 7-D head and an 8-D conditioner. Consider gear for an engagement replication and block as a simpler geometry control. Use measured trajectories in the analysis-only datasets for annotation and diagnostics, with their own reported scope.

## Adapter usage

`tacloop.datasets.open_dataset` uses local data only. The registry names are `tacmind`, `openvitac` and `tactile-bench`. The readers emit RGB `uint8` arrays in `(view_or_sensor, time, height, width, channels)` order. `cam_size=(height,width)` defaults to `(256,256)` so differently sized views can be stacked. Tactile geometry is native unless `tactile_size` is provided. `proprio` is the decision row, `timestamp` is that row's time in seconds, and `action`, when present, is `(action_horizon, action_dim)`. OpenViTac preserves its native stored action vector, TacMind decodes the affine arm inputs, and the analysis readers return `action=None`. Torch layout conversion and downstream training are outside the adapter.

```python
from tacloop.datasets import WindowConfig, open_dataset
from tacloop.datasets.preprocessing import fit_preprocessing

train = open_dataset(
    "tacmind", root="/local/TacMind/precision/04/episodes",
    window=WindowConfig(history_frames=32, action_horizon=16, action_offset=0),
    split="train", seed=0,
)
val = train.for_split("val")
item = train[0]
# Optional once unloaded rest frames have been labeled:
# stats = fit_preprocessing(train, rest_frames=train_rest_labels)
```

`action_offset` is the first target row relative to the observation decision row. Offset 0 selects `action[t:t+horizon]`, and offset 1 selects `action[t+1:t+1+horizon]`. Use `stride` to choose decision rows at a fixed native frame increment. An analysis window has `action_horizon=0` and zero action duration. TacMind timestamps are recording-relative from `control_dt`, OpenViTac timestamps come from Parquet, and tactile-bench uses the physics-step index divided by 120. Split assignment uses the existing deterministic episode split helper unless explicit `train`, `val`, `test` ID lists are given. For TacMind and tactile-bench, episode IDs include task and seed. Use a separate dataset per task/sensor profile. Explicit memberships may be empty for a small local smoke fixture.

The adapter stores the episode catalog and one cumulative window count per active episode. Data access opens a local file read-only, slices numeric fields, and decodes image windows on demand. OpenViTac MP4 decoding discards frames before the requested range, so random access cost depends on episode position. TacMind's indexed H.264 reader decodes intersecting blocks. Native file tests use `h5py`, Pillow, PyAV and PyArrow. Production TacMind HDF5 also needs `hdf5plugin` for the release writer's Zstd-filtered numeric fields. `fit_preprocessing` accepts a callable `(episode, row_slice) -> boolean mask`, with one shared mask or one mask per sensor. It computes pixelwise rest templates, per-sensor tactile residual moments and vector proprio/action moments from raw training rows in chunks. Validation and test samples reuse the resulting fit.

## Verification

The unit tests generate small Parquet/MP4, packed H.264/HDF5 and JPEG/HDF5 files locally. They check deterministic disjoint splits, bounds at episode boundaries, offsets 0/1/3, train-only normalization reads, affine command decoding and no synthetic command labels in analysis data. They do not establish benchmark performance. Run `python -m pytest -q -ra tests/test_benchmark_datasets.py` with NumPy, PyTorch, Pillow, h5py, PyAV, PyArrow and pytest installed. See the audit for metadata and physical release schema commands.
