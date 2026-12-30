# Recog 07 direct temporal consumer

This module consumes one signed development key at a time. It never issues a job, retries a reset, adjusts a command, starts training or changes the TaskSuccessMonitor verdict. The controller owns every GPU lease, inference release, assignment, archive transfer and storage decision.

The source at `1ab5b29a2397063ed349577bdf742a09dd9d4676` supplies the ST consumer, Direct response gate checks, rollout format and compressed evidence path. The Current Only wire contract and sensor checks follow the historical Table 3 run at `1be564b6d3731a90cca03d1879436ecc857aa7a0`. The upstream Adaptive client and TacMind observer came through `c9a37c55810116ac5284dec0be8b436d319578cc`.

## Input contract

Set `CASR_DIRECT_TEMPORAL=1` **before** importing any CASR module, including on CPU. The only allowed modes are D_SHORT and D_CUR, both with Direct parent and intact spatial features. The control period is 50 ms. The 16-action block supplies four commands per planning request, with a potentially shorter terminal prefix.

| Field | D_SHORT | D_CUR |
| --- | --- | --- |
| rgb_indices, decoded | t−16 through t | t × 17 placeholders |
| wire_rgb_indices, before lossless deduplication | t−16 through t | only t |
| history_source_indices, second visual read | t−16 through t−1 | t × 4, real current clip |
| current_indices | t × 4 | t × 4 |
| touch_indices and wire_touch_indices | t−31 through t | t−31 through t |
| length and valid | min(t,31), t > 0 | min(t,31), t > 0 |

Negative ticks are left-padded with observation zero. The sender and offline scorer check both wire and decoded SHA-256 values. A D_CUR request never fetches earlier camera values to build model inputs. Both modes preserve the independent clock governing the second read, the full tactile history and its last pair. The native recorder still archives four sensor streams at every boundary. No privileged field is sent to the model. Every response requires 20 × 16 × 3 gate readings, with active gf and gh, inactive gq = −1, and exact keyed noise.

## Controller integration

The immutable renderer bundle is rooted at `$CASR_RUN/src/$CASR_GIT_REVISION`. The UUID lease supplies `CASR_BASE`, `CASR_RUN`, `CASR_GPU_UUID`, `CASR_GIT_REVISION`, `CASR_PACKAGE_SHA256`, and `CASR_LEASE`. The normal Sim 5.1 launcher is `bash scripts/casr_direct_temporal/sim/sim.sh recog07 SOCKET QUEUE` inside the existing signed lease. The socket and empty `queue_*` directory are direct children of the run root. The workstation wrapper `desktop.sh SESSION` creates the lease around the same launcher and requires the existing absolute `CASR_LOCK_ROOT` campaign directory, `CASR_PRIOR_LOCK`, `CASR_KIT51_ENV` and `CASR_KIT51_SHA256`. It uses the [process-scoped Kit compatibility package](../../casr_st/rollout/kit51/README.md) only in that leased process. The task never changes system settings.

Wait for the actual device check and `TAC_READY`. A single authorised producer publishes `ready.json` atomically. Use the same grant fields as the ST protocol.

- Identity includes run_id, task, mode, seed, scene, attempt, out, ablation_id, parent_mode, visual_sampling and spatial_rule.
- The plan binds config_hash, train_hash, checkpoint_sha256, cache_sha256, protocol_sha256, split_sha256, revision and train_revision.
- The worker checks the per-model deployment release and returns its actual identity before the consumer enters a reset. The consumer rejects any mismatched scene, source, visual input contract, bank, protocol or checkpoint.

The exclusive claim is `active.json`. The only native output is `$CASR_RUN/rollout/recog07/MODE_sSEED/SCENE`. Accept `done.json` only after the active claim disappears and the original receipt agrees. Official failures and timeouts are valid terminals. An exception leaves the active claim for inspection. A recorded terminal may never be repeated to fill a capture gap. Only the master may reconcile an interruption. The queue exits on `STOP` between keys.

Each complete four-stream boundary occupies 1,665,024 bytes. A 552-command episode has 553 boundaries, or 920,758,272 bytes before metadata and compression. Reserve space for both raw buffers and the verified archive. These tools do not remove either.

## CPU checks

Run from the source root in an environment with the existing CPU-readable PyTorch, NumPy, OpenCV, PyAV with libx264, tar and zstd. No Isaac imports are needed for scoring.

```bash
export CUDA_VISIBLE_DEVICES='' CASR_DIRECT_TEMPORAL=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD"
python -m pytest -q -rs -p no:cacheprovider tests/casr_direct_temporal/sim/cpu_checks.py
python tests/casr_direct_temporal/sim/audit_packets.py --st "$ST_RUN" --current "$CURRENT_RUN"
```

The optional real-packet audit uses only the previously recorded seed-0 scene 9000 NF_SHORT and NF_CUR sensor streams and input hashes. It exercises the Direct codecs without invoking a model or starting a server. These are reference observations and contribute zero results to the supplement.

For an existing signed `KEY=recog07/MODE_sSEED/SCENE` use the native verifier before any transfer. The score command emits JSON to stdout. The SHA-256 of the archive is returned in its archive field. The media directory contains the untouched episode's score.json and video.mp4. Each frame is checked for decoding, dimensions and its exact 20 Hz presentation timestamp.

```bash
python -m casr_direct_temporal.sim.score --out "$CASR_RUN/rollout/$KEY" \
    --media "$CASR_RUN/media/$KEY" --archive "$CASR_RUN/evidence/$KEY.tar.zst"
python -m casr_direct_temporal.sim.verify --out "$CASR_RUN/rollout/$KEY" \
    --media "$CASR_RUN/media/$KEY" --archive "$CASR_RUN/evidence/$KEY.tar.zst" \
    --archive-sha256 "$ARCHIVE_SHA256"
```

A second verification can run on compact records after raw buffers have been mirrored and the master has confirmed their checksums. Without a local archive or original frames, the result explicitly reports `indexed_only`. This status does not certify the remote copy. With a specified archive and known digest the verifier streams and checks every member against the sealed receipt. For a capture fault, `score --out DIR --recover` reports recoverable native evidence on stdout without fabricating a completion or media. A missing lift verdict is left unknown.
