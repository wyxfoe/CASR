# tacloop — Contact-conditioned, action-queryable video memory

Frozen video foundation model + discrete tactile tokens + a query that is re-formed
and re-fired inside a weight-shared action loop.

## Positioning (read before writing any claim)

The naive framing "tactile guides the retrieval of visual history" is **already
covered**: VT-MUSE (arXiv 2608.21290) Stage 2 performs `C = CrossAttn(Q_tactile, M, M)`
and its Stage 3 policy performs `X'_act = X_act + g·CrossAttn(X_act, U_VT, U_VT)`,
i.e. the readout is already conditioned on the action tokens.

Our delta is exactly two things, and nothing else:

1. **Tactile enters the action-side query.** VT-MUSE uses tactile during
   representation learning and drops it from the policy-stage query.
2. **The read is repeated.** VT-MUSE reads at two fixed layers; here the read is
   re-fired every loop with the *updated* action hidden as the query.

Equivalently: VT-MUSE = `Attn(X_act, M)`; ours = `Attn(LN(H_k + Attn(H_k, Z, Z)), M)`
for k = 1..K.

## What we do NOT claim

- V-JEPA 2 itself (not our contribution).
- VQ-VAE itself (a design choice; VT-MUSE reaches 95% real-world success with a
  continuous latent, so "discrete is necessary" is not defensible).
- Parameter sharing as a latency win (must be measured, not asserted).

## Modules

| file | role |
|---|---|
| `video_memory.py` | frozen V-JEPA 2 → addressable memory, keeps time slot / spatial pos / camera id |
| `tactile_tokenizer.py` | temporal VQ-VAE over gel RGB history, EMA codebook |
| `casr.py` | touch→action, action(+touch)→video retrieval; zero-init output |
| `looped_dit.py` | 3 shared blocks × 4 loops = 12-layer equivalent; re-query each round |
| `policy.py` | flow matching over continuous actions; loop K and NFE kept separate |

## Two iteration processes, kept distinct

| iteration | what changes |
|---|---|
| transformer loop (K) | action hidden, and therefore the query used to read video |
| flow-matching integration (NFE) | x_τ along the ODE path |

## Known constraints

- Actions are **absolute joint positions**; a proprio-only linear probe reaches
  R² = 0.992. Absolute-action offline error cannot separate architectures.
  Report Δaction error, per-stage completion, perturbation recovery and latency.
- Data: 218 episodes, single task. Do not claim cross-task generality.
- The retrieval path must be shown to *matter*: mask the camera at contact moments
  and compare how much each variant degrades. Without that, "video understanding"
  is only a framing.

## Open item

`_aug_diff` generation is unconfirmed; the tokenizer reconstructs raw gel RGB and
derives its own temporal-difference target.

## Known issue (must resolve before the main run)

`scripts/train_policy.py` constructs `VideoMemory(...).eval().requires_grad_(False)`,
which freezes **the projection and the position embeddings as well as V-JEPA 2**.
INTERFACE.md specifies "freeze JEPA, train the projection". As written the frozen
JEPA tokens pass through a *fixed random* 1024->512 projection, so the memory the
CASP query reads is not adapted to the task.

It is internally coherent with the on-disk `mem` cache (a trained projection would
make the cached tensors stale), so the correct fix is one of:

1. cache the **raw** JEPA tokens (16x256x1024 fp16 per camera per decision, ~8 MB)
   and apply the projection at train time; train `proj` + `cam_emb`/`time_emb`/`pos_emb`;
2. keep the cache and accept a frozen projection, but then report it explicitly as
   a design choice and ablate it -- not as "we train the projection".

Option 1 is the intended design. Do not silently ship option 2.
