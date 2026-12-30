# Recog 07 temporal supplement

The package is a CPU-only consumer of already saved records. It never opens a model, a renderer or a network service. Python 3.10 and NumPy 1.26.4 were used for the archived comparison. Public and private runs write to new, empty directories. The workbook uses standard Office Open XML and requires no spreadsheet library.

## Public numerical reproduction

Run from the checkout with the release directory in `RESULTS` and a new output location in `DEST`. The four inputs are lossless, de-identified CSV files. The renderer ledger contains one row per episode with mode, seed, scene, renderer, receipt_sha256 and an optional evidence_sha256. The renderer column may also appear in the episode ledger.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.casr_direct_temporal.statistics \
    --episodes "$RESULTS/per_episode.csv" --models "$RESULTS/models.csv" \
    --renderers "$RESULTS/renderers.csv" --resets "$RESULTS/reset_inputs.csv" \
    --draws-out "$DEST.npz" --out "$DEST"
```

For a standalone copy, use `python path/to/statistics` in place of the module invocation. Copy the entire package directory. The NPZ stores integer indices into the ordered scene list, selection multiplicity, seed labels and the bootstrap seed. Keep this optional binary file in the private archive. The default run requires the entire 36-model, 720-terminal matrix. Use `--historical-only` exclusively with the frozen 30-model, 600-episode archive. It labels the two unavailable contexts N/A and omits unavailable interaction contrasts. Partial runs never fill in missing observations.

The episode CSV is sufficient for rates, contrasts, confidence intervals and strict physical subsets. Add the model ledger for stream, capacity, deployment and endpoint consistency checks. Without hardware provenance the corresponding outputs are unknown. Without reset evidence, detailed pose distances and individual first-channel comparisons are N/A. The six canonical hash fields in each episode still determine strict membership. Keep renderer labels and anonymized reset inputs with the published numerical tables for full reproducibility. The manifest reports input digests and the index matrix hash, computed over row-major little-endian int64 bytes.

## Private evidence audit

Run at the repository root. Set the four run-root variables to their respective private archives. The optional legacy input is the frozen ST `reset/reset_pairs.csv`. It is used only to verify and recover archived hardware labels by receipt digest.

```sh
python -m scripts.casr_direct_temporal.statistics.audit \
    --episodes "$RESULTS/per_episode.csv" --models "$RESULTS/models.csv" \
    --adaptive "$ADAPTIVE_RUN" --current "$CURRENT_RUN" --st "$ST_RUN" \
    --supplement "$SUPPLEMENT_RUN" --legacy-reset "$LEGACY_PAIRS" --out "$AUDIT"
```

The six endpoint and deployment receipts can be checked against both same-seed D and D_SPAVG through the private controller artifacts. The optional command below compares named tensor hashes, sampling streams, bank hashes, optimizer metadata, validation protocol, logs and the measured deployment bounds. The controller must also rehash checkpoint bytes in storage.

```sh
python -m scripts.casr_direct_temporal.statistics.endpoints \
    --historical-models "$ST_RELEASE/models.csv" --adaptive "$ADAPTIVE_RUN" \
    --st "$ST_RUN" --supplement "$SUPPLEMENT_RUN" --out "$ENDPOINTS"
```

Omit `--supplement` from the episode audit when auditing only the ten original conditions. The native audit requires full stage metadata from the ST episode ledger, including the two Current rows. For each model it uses the run root's `rollout/recog07/<mode>_s<seed>/<scene>` and `media/recog07/<mode>_s<seed>/<scene>`. The audit validates the stored official Boolean against the terminal, all per-step goal flags, measured poses, contact loads and the official geometry, release and stability behavior. It independently derives lift, continuity and post-command tracking. The image-based event categories are checked against the archived score and individual contact lists. The routine does not decode video or inspect raw sensor bytes. Media decoding and compressed archive readback require the separate media checks.

- `native_recheck.csv` and `native_audit.json` record the independent numerical checks.
- `reset_evidence.csv` contains private numeric poses. Keep it out of the public release.
- `reset_inputs.csv` contains only maximum absolute component differences for the same scene and training seed, first-frame hashes, counters and layout hashes. Use it for `--resets` in the public build. Offsets for reset and then initial observation are ordered as arm (mrad), finger (mm), cap position (mm), sign-aligned quaternion component, bowl position (mm), bowl quaternion component. For four-arm contrasts the maximum is taken over all six combinations.
- `historic_renderers.csv` can be joined with the new renderer entries from actual deployment records. Do not infer devices from model names.

## Statistical contract

The development grid contains scene IDs 9000–9004 and 9100–9114, with seeds 0, 1 and 2. The denominator for success and correct lift includes all valid trials, including timeouts. Placement is conditional on correct lift. Correct lift requires a target root rise of at least 15 mm from the first state, at most 60 mm from TCP and target load on gel or case, simultaneously for three consecutive states. All incoming observations and reports remain read-only.

`stage_metrics.csv` distinguishes three kinds of denominators. First explicit selection accuracy uses interpretable explicit choices. No clear selection uses all trials. Rejection, re-exploration and repeated contact use eligible events as defined by the frozen scorer. Unknown and ineligible counts stay separate. Continuity counts episodes satisfying the frozen command increment limits. Tracking is the median of per-episode mean absolute error over all seven arm axes and post-command states in mrad.

The same NumPy PCG64 seed 20261229 supplies 10,000 draws of 20 scenes with replacement. Each draw retains all training seeds and policy contexts for the selected scenes. Percentile endpoints use linear quantiles at 2.5% and 97.5%. Confidence intervals are descriptive and pointwise. For conditional placement, each draw pools successful placements over eligible lifts in its selected scenes. Empty denominators are N/A. Paired effects are means over scenes of seed-paired differences. A strict sensitivity subset uses identical reset and initial pose digests for joints, caps and bowl, including quaternion sign equivalence. It retains only represented scenes in each common draw and reports valid draw counts. With fewer than two clusters no interval is estimated. First-frame pixel agreement is reported independently.

- Table 3 uses variant minus intact Long. Its PP cells are rounded to one decimal only after subtracting counts. The raw absolute and bootstrap CSV tables retain higher precision.
- In `paired_effects.csv` the arms column is A|B for A minus B. The gains are G_long = Long − Current, G_short = Short − Current and D_temporal = Short − Long. The Current row in Table 3 has the opposite sign to G_long.
- In `interaction_effects.csv` the arms are A|B|C|D for (A−B)−(C−D), evaluated at the same scene and seed before resampling. CASR is NF. Each interaction can span −2 to +2 per matched key. Its wins, ties and losses count positive, zero and negative differences in differences. They do not encode a binary policy winner.
- `paired_outcomes.csv` preserves each matched key. `per_scene.csv` and `seed_directions.csv` expose heterogeneity. `paired_lifts.csv` splits all pairs into both, A-only, B-only and neither correct lift. Each contribution divides by the full paired denominator. Within-cell completion percentages are conditional descriptions and should not be interpreted causally.
- `table3.tex`, `table3_absolute.tex` and `table3_appendix.tex` use the LaTeX booktabs package. The XLSX workbook includes the underlying tabular results and an appendix with intervals and seed-specific counts. Zero denotes an observed zero only. N/A denotes unavailable data or an empty denominator.

A temporal contrast that changes window duration and sampling density cannot identify which aspect drove an outcome. Matching a nominal seed and scene does not imply matching physical poses or pixels. Even common correct-lift strata are selected after treatment. These restrictions apply to all reported effects.
