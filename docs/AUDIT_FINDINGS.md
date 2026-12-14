# Audit of the A/B/C/D mechanism screen

Scope: correctness of the evaluation metrics, fairness and coverage of the four
training runs, and what the mechanism screen can and cannot establish.
No model, checkpoint or metric definition was changed by this audit.

## 1. Metric definitions, as implemented

Source: `scripts/eval_policy.py`, `r2()` (line 127) and `summarize()` (lines
138-182). Predictions and targets are stacked to `(N, H, Da)` with `N` windows,
`H = 16` action slots, `Da = 8` raw action channels, and `anchor` is `a[t]`.

Per-channel sum of squares over windows, at horizon `h` with index `k = h - 1`:

- `SSE_c = sum_n (pred[n,k,c] - true[n,k,c])^2`
- `SST_c = sum_n (true[n,k,c] - mean_n true[n,k,c])^2`

and

- `action_r2  = mean_c (1 - SSE_c / (SST_c + 1e-9))`
- `delta_r2   = mean_c (1 - sum_n ((pred - anchor) - true_delta)^2 / (SST_c + 1e-9))`
  with `true_delta = true - anchor`
- `zero_base  = mean_c (1 - sum_n (true_delta)^2 / (SST_c + 1e-9))`
- `adj_error  = mean over (n, k' < k, c) of (diff(pred) - diff(true))^2`
- `adj_variance = mean_c var_n (diff(true)[n, :k, c])`
- `adjacent_diff_nmse = adj_error / adj_variance`

Aggregation is a uniform mean over the 8 channels; joints and the gripper are not
weighted differently. All quantities are in raw action units, i.e. after
`PolicyNormalization.raw_action`, so no standardized-scale number leaks into a
reported metric.

Two structural facts follow from these definitions and are NOT patched, per
instruction not to change metric results:

1. `adj_error` is uncentred while `adj_variance` is centred. A constant predictor
   therefore scores `(mean^2 + var) / var`, which exceeds 1 whenever the mean
   transition is non-zero. Verified in `tests/test_metrics.py`.
2. `delta_r2` and `adjacent_diff_nmse` have `SST`/`variance` denominators that go
   to ~1e-6 for the least-moving channel. When the model's error is 100x larger
   than the motion itself, both explode. They are reported unmodified; they are
   not interpreted as model quality.

## 2. Training coverage and fairness

Measured directly from the cache and the sampler code
(`scripts/train_policy.py:219` and `:551-556`).

| quantity | value |
|---|---:|
| training episodes in the split | 174 |
| training windows available | 83,311 |
| batches per epoch at bs=8 | 10,493 |
| steps actually run | 1,500 |
| fraction of one epoch | 14.3% |
| episodes actually visited | 27 of 174 |
| windows actually consumed | 12,450 |

The sampler shrinks over **episodes only** (`torch.randperm` over episode ids),
then walks each episode's windows in temporal order. The shuffle generator is
seeded `(seed + epoch) mod 2**64`, which is independent of the model RNG, so the
episode order is a deterministic function of the seed alone.

Consequence: all four arms consumed exactly the same 27 episodes in the same
order, because all four used `--seed 0`. The A/B/C/D comparison is therefore
like-for-like, but each arm saw ~15% of the episodes and ~15% of the windows.
Any conclusion is a statement about those 27 trajectories, not about the dataset.

Order used (reproducible from seed 0):

    ep188 ep199 ep161 ep144 ep064 ep125 ep179 ep038 ep082 ep086 ep203 ep214
    ep021 ep168 ep059 ep027 ep213 ep087 ep063 ep095 ep136 ep210 ep010 ep187
    ep123 ep056 ep012

Parameter counts, all four arms identical at 17,499,657 trainable:

| fusion | total | receives gradient | idle | idle tensors |
|---|---:|---:|---:|---|
| vision | 17,499,657 | 16,710,664 | 788,993 | entire tactile branch (`casr.q_act/k_tac/v_tac`, `norm_z`, `tac_gate`) |
| parallel | 17,499,657 | 17,499,657 | 0 | — |
| query | 17,499,657 | 17,499,656 | 1 | `casr.tac_gate` |
| hybrid | 17,499,657 | 17,499,657 | 0 | — |

The idle count in the `vision` arm is the 0.79M tactile projection kept deliberately
so parameter counts match across arms.

## 3. Sampling-start audit (is any action R2 taken from a GT-contaminated start?)

- `scripts/eval_policy.py:97-99` draws `latent` from a seeded `torch.Generator` and
  passes it as `shape=` to `policy.sample`. All reported action metrics start from
  Gaussian noise. Verified.
- `compute_loss` is given the injected `noise` and `tau`, so the reported flow MSE
  is the training objective's value, not an inference result.
- `VisuoTactileFlowPolicy.forward` in eval mode calls `sample(shape=torch.zeros(...))`.
  No reporting path uses it; it is a live hazard for future callers.
- `scripts/check_roundtrip.py:42,61` uses `shape=x_tau`, i.e. the noisy ground-truth
  action as the sampling start. It is a determinism check only and must never be
  quoted as a prediction result.

## 4. Modality sensitivity (existing checkpoints, 128 val windows)

`sensitivity = ||a_real - a_intervened|| / ||a_real - mean(a_real)||`, with the
intervention being a deterministic donor swap of the whole modality sequence and
everything else held fixed. Values are per horizon, from the shipped run.

| arm | fusion / read | tactile -> action | video -> action |
|---|---|---:|---:|
| A | vision / fixed | 0.0000 | 0.0497 / 0.0512 / 0.0522 |
| B | vision / refresh | 0.0000 | 0.0419 / 0.0408 / 0.0433 |
| C | query / fixed | 0.1008 / 0.0986 / 0.0985 | 0.0504 / 0.0451 / 0.0491 |
| D | query / refresh | 0.0846 / 0.0899 / 0.0873 | 0.0278 / 0.0246 / 0.0273 |

(t+1 / t+8 / t+16.)

Reading:

- A and B are exactly 0 because `fusion=vision` removes every tactile path, so the
  metric is structurally zero there and cannot be used to argue "tactile is useless".
- C and D are non-zero, so touch does reach the action whenever the query carries it.
- C is more tactile-sensitive and more video-sensitive than D, consistent with D
  being the worse-trained arm, not with D using touch better.
- Sensitivity is not benefit. A model can be sensitive to an input and still be
  harmed by it; these numbers say the wiring is live, nothing about quality.

## 5. Status of the remaining audit items

Done and reproduced:

- metric definitions, and the four tests in `tests/test_metrics.py` (4 passed),
  including the two known denominator pathologies, reported unmodified;
- sampling-start audit (section 3);
- training coverage and parameter participation (section 2);
- `fixed` vs `reuse` are numerically identical in eval: `check_forward.py`
  check `fixed_equals_reuse`, max |difference| = 0.0;
- modality sensitivity on all four existing checkpoints (section 4).

Outstanding, and what each needs:

1. Per-dimension raw export (`scripts/audit_metrics.py`) for A and C. The script
   exists and compiles; the remote run was relaunched after a device-placement bug
   (`policy.to(device)` was missing) and has not reported yet.
2. Read-mode swap at inference only (A fixed->refresh, B refresh->fixed, C
   fixed->refresh, D refresh->fixed). `audit_metrics.py --read-mode` and
   `eval_policy.py` both accept the checkpoint's own mode; the swap needs one run
   per (arm, mode) pair on the same windows.
3. Tactile interventions: time-shifted history, last-frame repeat, cross-episode
   same-phase swap, no-contact reference. Only the whole-sequence donor swap is
   currently implemented.
4. Video interventions: last-frame repeat and reversed early history, applied
   before the V-JEPA encode.
5. Per-loop hidden / query / retrieval / residual norms, and the separation of
   intervention-induced attention change from true loop-to-loop change.
6. Eight fixed Gaussian seeds per window to split sampling error from trajectory
   error.
7. Hold baseline, state-only linear probe and the four policies re-scored on the
   identical windows with episode-level paired bootstrap and 95% CI.
8. Action trajectory plots on 10 shared windows, contact and non-contact.

### Split identity across arms

All four manifests record the same split hashes and the same `used_episodes`:

    train sha256 7bbcc5a799...   val b7cf7c0f7c...   test f126e4e2df...
    used: train 174 episodes, val 22 episodes, seed 0

so the comparison is not confounded by a different split, a different seed, or a
different visible subset.

## 6. The policy is worse than "hold still" at every horizon

Per-dimension export, 32 held-out windows, raw action units. `hold` predicts that
the action at `t+k` equals the current action; its error is exactly the displacement
the policy has to produce, so `hold_rmse == motion_rms` by construction.

| arm | horizon | joints RMSE | hold RMSE | ratio |
|---|---|---:|---:|---:|
| A vision/fixed | t+1 | 0.1206 | 0.0047 | 25.7x |
| A | t+8 | 0.1254 | 0.0330 | 3.8x |
| A | t+16 | 0.1334 | 0.0582 | 2.3x |
| C query/fixed | t+1 | 0.1057 | 0.0047 | 22.5x |
| C | t+8 | 0.1084 | 0.0330 | 3.3x |
| C | t+16 | 0.1198 | 0.0582 | 2.1x |

Gripper behaves the same way (12.8x / 1.6x / 1.4x for A). The channel-mean
predictor is worse still (RMSE 0.24), so the ordering is

    hold  <<  policy  <  channel-mean predictor

Why this coexists with an action R2 of 0.73-0.78: R2 uses the variance of the
absolute pose across windows as its denominator, which is dominated by the spread
between windows (~0.3), while the within-window motion is ~0.005-0.06. A model that
reproduces the average pose of each window scores well on R2 while never predicting
motion. **The absolute-action R2 must not be reported as evidence of a working
policy.**

Implication for H1/H2: at 1,500 steps both arms are in the regime where they lose
to a zero-effort baseline, so the 0.043 R2 gap between C and A compares two
undertrained models. C is uniformly better (12% lower joint RMSE at every horizon),
which is a real but small difference against a much larger gap to the baseline.
No claim about tactile-conditioned retrieval can be supported from these runs.
