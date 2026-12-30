# Direct fusion and visual history in Recog 07

## Question and comparison

Does a direct tactile residual also benefit from past visual observations? Does CASR gain more than Direct when the visual sampling schedule changes? We compared 12 configurations on the same 20 development scenes and three training seeds. We reused 30 historical checkpoints and 600 terminal records. The only new runs were six Direct checkpoints trained for 8,000 optimizer updates each, followed by 120 normally sensed trials. There were 39 new successes and 81 valid timeouts. All 120 keys were attempted once.

Long uses the 16 strictly past observations from offsets −31, −29, …, −1. Short uses offsets −16, −15, …, −1. Both schedules supply 64 history tokens. Current retains the second visual read and the real observation-validity mask. Its two visual reads use the current encoding without accessing earlier RGB content. Both Direct variants retain instantaneous tactile features, the 32-frame tactile history, the direct residual and the two dynamic gates. The Direct query has no tactile correction. The matched checks include 119 parameter tensors and 24,190,218 active parameters. Spatial Average retains the Long sampling schedule.

## Outcomes

The entries give correct lifts and official successes, in that order, each out of 60.

| Policy | Current | Short | Long | Spatial Average |
|---|---:|---:|---:|---:|
| Vision | 31, 28 | 50, 38 | 48, 38 | 52, 44 |
| Direct | 16, 14 | 44, 25 | 40, 24 | 30, 12 |
| CASR (NF) | 23, 20 | 43, 36 | 33, 28 | 39, 33 |

[Table 3](table3.tex) reports variant minus Long in percentage points. [Absolute results](absolute_results.md), [intervals and seed counts](table3_appendix.md), [stage denominators](stage_metrics.csv) and the [workbook](table3.xlsx) retain the underlying performance measures.

For Direct, Long increased correct lift by 40.0 points [23.3, 56.7] and success by 16.7 [0.0, 35.0] relative to Current. With Short the gains over Current were 46.7 [30.0, 61.7] and 18.3 [1.7, 35.0]. The number of trials without a clear selection fell from 27 with Current to 6 with Long and 5 with Short. Once a correct lift occurred, Direct completed 14/16, 24/40 and 25/44 trials, respectively. Eligibility for that conditional proportion differs across configurations.

Changing from Long to Short increased Direct success by one trial, or 1.7 points [−18.3, 20.0]. The seed-specific changes were −15, +25 and −5 points. The same changes were +10, +10 and +20 for CASR, with a pooled gain of 13.3 [−1.7, 28.3]. Vision recorded 38 successes under each schedule. Vision also had the highest observed success count in each context.

## Interactions

For each row we computed the within-trial change for CASR and subtracted the same change for Direct. Brackets denote pointwise paired scene-cluster percentile intervals. A seed triplet lists the signed changes in training-seed order. All values are percentage points.

| Change | Correct lift | Lift by seed | Official success | Success by seed |
|---|---:|---:|---:|---:|
| Long minus Current | −23.3 [−36.7, −10.0] | −45, −15, −10 | −3.3 [−25.0, 16.7] | −20, +5, +5 |
| Short minus Current | −13.3 [−30.0, 3.3] | −30, −15, +5 | +8.3 [−15.0, 30.0] | +5, −10, +30 |
| Short minus Long | +10.0 [−6.7, 26.7] | +15, 0, +15 | +11.7 [−13.3, 35.0] | +25, −15, +25 |

Direct gained more correct lifts from Long relative to Current in all three seeds. All three success interactions include zero. Under Short, CASR exceeded Direct by 18.3 points [3.3, 31.7] in success. Its advantage in this configuration is compatible with considerable uncertainty in the difference between sampling effects.

## Where the differences appeared

Each row partitions all 60 pairs by correct lift. The two success columns give counts in CASR, Direct order. Single-sided counts compare the successes in the CASR-only lift cell and the Direct-only lift cell.

| Context | Both lifted | CASR only | Direct only | Neither | Successes when both lifted | Single-sided successes |
|---|---:|---:|---:|---:|---:|---:|
| Current | 10 | 13 | 6 | 31 | 7, 9 | 13, 5 |
| Short | 34 | 9 | 10 | 7 | 27, 23 | 9, 2 |
| Long | 26 | 7 | 14 | 13 | 22, 15 | 6, 9 |
| Spatial Average | 23 | 16 | 7 | 14 | 20, 12 | 13, 0 |

With Short both policies selected correctly on 43 of 55 trials with an explicit selection. They lifted correctly in 43 and 44 trials. CASR and Direct finished 36/43 and 25/44 of those lifts. Of the 11 additional CASR successes, four came from trials in which both lifted correctly. The remaining seven were the net contribution of different sets of single-sided lifts. Six CASR lifts and 18 Direct lifts did not reach the placement geometry, and one lift per policy missed stability. The decomposition is descriptive because lift is itself a policy-dependent event.

The paired Short success record was 17 wins, 37 ties and 6 losses for CASR. All six losses remain in the ledger. They occurred in scenes 9000, 9107 and 9112 for seed 0, and 9000, 9002 and 9106 for seed 1. Under Current, Direct finished more of the jointly lifted pairs. Under Long, CASR lifted correctly less often but completed more trials.

## Audit and scope

The analysis uses 10,000 shared scene draws with replacement from 20 scenes, PCG64 seed 20261229, retaining each sampled scene's three seeds and all model configurations. Each interaction is computed within the same draw. The intervals are the 2.5th and 97.5th percentiles, with no multiplicity correction. Official success and correct lift use all valid trials. Conditional placement uses correctly lifted trials. Event metrics retain their own denominators.

The simulator used 100 Hz physics, 20 Hz control, a four-action prefix, ten midpoint steps and the original success monitor. The physical lift check requires three consecutive observations with at least 15 mm rise, a TCP distance at most 60 mm and valid physical loading. Two audit paths agreed on all 720 trial records. The new trials contained 13,551 planning requests. Every new video was decoded independently. Among 236 probes, 230 had a matched tactile read, two were ambiguous, and four had no new attributable frame pair. All trials were retained. Fourteen planning round trips exceeded ten seconds of wall time. The simulated control clock remained intact, so these trials cannot demonstrate uninterrupted real-time deployment. Archive and wall-clock exceptions are documented in [exceptions.csv](exceptions.csv).

Within each context, the two policies had identical verified initial physical states in 60/60 pairs. No pair had identical initial RGB packets. Long and Current used the L20. Short and Spatial Average used the RTX 5090. Across the two platforms the largest initial object coordinate discrepancy was approximately 0.0051 mm. The strict cross-device subset is empty, so its estimate is unavailable. The Short schedule changes both temporal span and cadence. These development results support a context-specific difference in observed completion rates. They do not establish an exclusive benefit of dense sampling for CASR, a general advantage over Vision, or a causal mechanism for transport or placement. No additional experiments were run.
