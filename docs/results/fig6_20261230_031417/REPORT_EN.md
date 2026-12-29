# Cap Retrieval · Figure 6 evidence report

**The matched policy comparison is unavailable.** All 13 source episodes and 39 planning requests were identified against the frozen records. Two of 78 keys have complete historical projection caches. Neither has a matched cross-policy readout. The primary 52–48 change and the 56–48 follow-up each cover zero of 13 tracks, nine scene–seed groups and five scenes. Missing fields are blank. A zero denominator says nothing about whether the policies agree.

## What is observed

The seven CASR and six Vision source episodes all start by touching the non-target crosshatched cap. Physical contact is recorded at 100 Hz. Planning requests at control steps 48, 52 and 56 occur at 2.40, 2.60 and 2.80 s. Step 52 is the first plan that can read the contact signal. Vision uses the same event clock and omits touch. Both current views lack a detection of the target on every selected request. The target is detected in the external view of frame 27 on all 13 trajectories and in the wrist view on none. A missing detection does not imply complete occlusion.

The early external slot uses eight historical frames at stride two. Frame 27 represents that slot for display as its membership moves. The late slot uses frame 43. Each map summarizes 20 velocity evaluations, eight heads and predicted positions 0–3. The denominator of each historical weight is the full set of 64 keys. The current bank has 32 keys. Neither visual map includes a gate multiplier.

For the recorded source policy, early external mass E fell on nine trajectories and rose on four. Scene 9106 had four decreases. Scene 9103 had one increase and no other selected trajectory. Scenes 9104 and 9110 contained both directions. The descriptive mean change is −2.47 percentage points with scenes weighted equally after averaging sources within seed and seeds within scene. The direct trajectory mean is −5.25 points. These averages mix source policies and cannot measure a policy contrast.

| Source episode | E at 48 | E at 52 | Change in pp | Temporal TV over 64 keys | Temporal TV within the early slot |
|---|---:|---:|---:|---:|---:|
| T_353, CASR | 73.31% | 58.81% | −14.51 | 0.356 | 0.215 |
| T_285, CASR | 69.95% | 70.42% | +0.47 | 0.275 | 0.134 |
| T_359, Vision | 52.34% | 45.36% | −6.98 | 0.229 | 0.203 |

Temporal TV compares two times on a single recording. Within-slot TV renormalizes the 16 cells separately at each time. T_285 illustrates spatial redistribution with little net change in E. The preregistered TV between policies on identical inputs remains unmeasured. Neither T_359 nor any other independent rollout substitutes for the missing Vision evaluation of T_353. No attention trace is available at 56.

## Evidence quality

- Three unmodified four-stream episode archives were available. Sparse native images and authenticated model inputs preserve additional frames. All 39 responses include original actions, gates and noise. Input coverage is 33 source requests and 21 requests with all modalities for both policies. The six Vision episodes lack the required original tactile windows. Their six current RGB pairs at 56 are also unavailable.
- All six historical checkpoint digests agree with training and deployment receipts. No original policy checkpoint was available for a fresh file hash. The tactile encoder and vision backbone were checked independently. The four normalization arrays match the tensor digests in all six receipts.
- Previous H200 captures supply 2 complete source keys and 24 source keys with only positions 0–3. The latter support explicitly marked previews. No other positions were inferred. Archived response checks are byte-exact for the 26 retained traces, with the two complete responses authenticated by their original capture checks. No model ran during this review.
- Independent FP64 reconstruction checked 2,170,880 weights and 3,440,640 readout elements across history, current vision and available tactile banks. Maximum absolute error was 3.170500 × 10⁻⁶ or less. The largest elementwise error divided by its own allowed bound was 0.02678. The bound is 5 × 10⁻⁵ times (1 + |actual|). The maximum row-sum error was below 1.86 × 10⁻¹⁴.
- Object positions were fixed without attention. Seven tracks share a candidate cell. Three show unstable visible centroids. Only T_266, T_465 and T_469 have distinct stable reference cells. This geometric eligibility yields no matched object comparisons.

The temporal window, joint state, camera pose and native noise vary across plans. The two policies were trained separately. Historical visibility, attention allocation and behavioural utility are different questions. This selection cannot establish a tactile effect, causal control mechanism or improvement in task success.
