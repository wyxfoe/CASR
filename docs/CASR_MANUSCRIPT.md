# Does contact improve the choice of visual evidence during action generation?

Working manuscript section. This section reports validation experiments. The test partition remains sealed.
The initial screen uses a frozen real-data tactile encoder. The follow-up study below trains
paired tactile encoders in simulation and uses a shared policy across tasks.

## Hypothesis

A tactile measurement taken after the camera last observed a scene may determine which part of that scene matters. We ask whether allowing this measurement to change the video query improves the generated joint trajectory when the same measurement is already available through a direct residual.

## Comparison

For a noisy action chunk $x_\tau$, the four-block flow transformer forms action tokens $H$. Let $U=\mathrm{LN}(H)$, $T=\mathrm{Attn}(U,Z,Z)$ be the tactile readout, and $M$ the video memory. We compare two queries

$$
Q_p=\mathrm{LN}(U), \qquad Q_h=\mathrm{LN}(U+T).
$$

In both cases the readout is $\mathrm{Attn}(Q,M,M)+gT$, followed by the same feed-forward layer and projection. The direct tactile gate $g$ is learned in both variants. Shared noise, matched initial weights and paired episode splits make the comparison sensitive to the contribution of query modulation.

For mechanism testing we hold the video, proprioception and initial noise fixed. We replace the tactile stream used to construct $Q$ and preserve the native direct residual. A complementary intervention replaces the residual stream and keeps native touch in the query. Subsequent action states are allowed to evolve under the chosen intervention. The parallel model provides a structural null for the query intervention.

## Measurements on released demonstrations

Each task has 80 training and 10 validation trajectories. We pair three training seeds and four sampler draws per window. Each flow model predicts the next 16 measured states at 60 Hz. The released simulations lack recorded actuator targets. We average squared errors over draws, seeds, windows, frames and seven joints before taking the square root. Positive intervention effects indicate increased prediction error after substitution.

| Task | Parallel RMSE (mrad) | Hybrid RMSE (mrad) | Hybrid query swap (mrad²) | Hybrid direct swap (mrad²) |
|---|---:|---:|---:|---:|
| Weight classification | 6.861 | 6.905 | −0.027 | +61.33 |
| Hardness classification | 6.682 | 6.655 | −0.014 | +99.09 |
| Pull drawer | 3.276 | 3.268 | −0.0006 | +1.43 |

![Matched readout and intervention experiments](figures/casr_retrieval.png)

The direction of the architecture difference changes across training seeds on every task. In the two sorting tasks the crossed 95% resampling intervals for the query intervention are [−0.343, 0.261] and [−0.207, 0.178] mrad². The corresponding intervals for the direct intervention are [53.40, 69.45] and [89.36, 108.18] mrad². The parallel query substitution leaves all predicted actions unchanged.

## Interpretation

Direct tactile input strongly affects predictions under these substitutions. The observed changes in video attention at a fixed action state have no reproducible counterpart in joint accuracy here. Replacing the query stream also fails to produce a consistent difference between masking the target plate and masking the other plate.

## Limitations

Plate positions are fixed in the released sorting tasks. A policy can learn a class-to-side mapping without locating the target plate in the video. Opposite-class donors also differ more in proprioception than same-class donors. The magnitude of the direct substitution effect can therefore include disruption of cross-sensor consistency. Spatial masking after a contextual video encoder can leave information available elsewhere.

In eight live handoffs the scripted prefix first lifted the block. The two policies then lost the object during the next 0.8 s. Mean jaw position at handoff was 2.936 mm and the first predicted targets were 4.018–4.165 mm. These trials expose a control mismatch when measured positions serve as setpoints. They cannot distinguish retrieval quality or estimate full-task success.

## Crossed mass and layout

### Hypothesis

An action policy should change direction when a target moves in the remembered scene, even when touch and proprioception remain fixed. A separate question is whether the tactile query improves a policy that can already use touch directly.

### Comparison

We generated 24 training and three held-out validation geometries with two masses and two plate layouts per geometry. The other three geometries were reserved for testing. A pre-contact, two-camera clip ends 2.25 s before the handoff. For each layout the two masses share one valid clip. At the decision point both layouts share the same tactile history and measured proprioception for a given mass. The policy receives no object class, plate position or command history.

We score the first 16 commanded targets before carry motion reveals the direction. The predicted chunk is assigned to the nearer of two expert command sequences for the same mass and geometry. Each pair counts as correct only when the predictions for both layouts point to their respective targets. With three training seeds and four common Gaussian draws per window, we obtain 144 predictions, grouped into 72 layout pairs. These draws share only three independent validation geometries.

The four-block transformer starts from a 16×8 standard Gaussian array. It projects the current action to width 512 at every velocity evaluation. The input readout queries memory at this projection. The later readout uses the output of the first time- and state-conditioned block. Both have 23,149,577 parameters and use ten midpoint steps.

In the paired condition we allocate 32 of the 128 training examples to eight geometry groups at flow time zero. The four combinations of mass and layout within a group receive the same Gaussian sample. In addition to the ordinary velocity loss, we penalize the mean squared seven-joint interaction component $(e_{00}-e_{01}-e_{10}+e_{11})/4$, where $e_{ij}$ is the velocity error for layout $i$ and mass $j$. Additive errors depending on only one factor cancel in this component. The other 96 examples use uniform flow time. Both the per-window error definition and the inference sampler are unchanged.

### Measurements

The following table uses paired training and reads at the action projection. Substitution effects are relative to the same model with native observations.

| Readout | Direction | Both layouts | RMSE (mrad) | Query swap (mrad²) | Direct swap (mrad²) | Video swap (mrad²) |
|---|---:|---:|---:|---:|---:|---:|
| Vision | 72/144 | 1/72 | 20.776 | 0 | 0 | 1.09 |
| Parallel | 144/144 | 72/72 | 0.973 | 0 | 874.58 | 874.59 |
| Hybrid | 144/144 | 72/72 | 0.932 | 0.008 | 869.92 | 870.26 |
| Query | 117/144 | 45/72 | 12.779 | 550.42 | 0 | 550.39 |

The query-only policy achieved 95.8%, 50.0% and 97.9% accuracy across training seeds. The corresponding query substitution effects were 805.85, 0.01 and 845.40 mrad². The parallel and hybrid models achieved perfect direction accuracy in all three runs.

The hybrid model reduced RMSE by 4.16% at the input projection. The parallel-minus-hybrid MSE difference was 0.077 mrad² with a descriptive 95% resampling interval of [−0.012, 0.147]. After the first conditioned block, parallel achieved 0.893 mrad and hybrid 0.990 mrad. The corresponding difference was −0.183 mrad² [−0.777, 0.136]. Moving the read to the first conditioned block lowered parallel RMSE by 8.25% across the pooled runs.

![Direction, tactile pathway and video key/value interventions](results/casr_crossed/handoff.png)

With identical training data and 2,500 optimizer updates per run, the choice of training condition mattered more than the position of the readout. Each entry below reports the first-chunk joint RMSE in mrad and the number of matched pairs with both directions correct.

| Readout position | Model | Standard flow matching | Paired training |
|---|---|---:|---:|
| Input projection | Parallel | 20.809 · 0/72 | 0.973 · 72/72 |
| Input projection | Hybrid | 20.929 · 0/72 | 0.932 · 72/72 |
| After block 1 | Parallel | 20.796 · 0/72 | 0.893 · 72/72 |
| After block 1 | Hybrid | 20.773 · 0/72 | 0.990 · 72/72 |

### Interpretation

Paired training improved the joint use of touch and remembered layout across the two models and both readout positions. When direct tactile input was available, its substitution had a much larger effect on command prediction than replacing only query touch. A query-only policy learned the decision in two of three runs. The third run remained at chance.

For the query-only model, replacing only the video keys with those of the corresponding reversed layout increased RMSE from 12.779 to 25.835 mrad. Replacing values alone yielded 14.359 mrad. Replacing both reproduced the complete visual substitution. The target-minus-other masking effect in the hybrid model was +77.747, −0.008 and −0.009 mrad² across seeds. These experiments establish sensitivity to the remembered layout. The spatial interventions leave reliable goal-plate localization unresolved.

### Limitations and next step

Only three validation geometries were available. Their four conditions share pre-contact observations, and predictions within a group share sampler noise. The initial paired condition changed flow-time sampling, noise sharing and the interaction penalty together. We separate these interventions below. Offline expert histories cannot establish closed-loop success.

[Per-arm results and training seeds](results/casr_crossed/results.csv) · [Paired training](results/casr_crossed/factorial.json) · [Standard flow matching](results/casr_crossed/fm.json) · [Visual interventions](results/casr_crossed/localization.json)

## When can a tactile query recover a decision from video?

### Training components

We hypothesized that aligned action noise would make fine contact differences easier to use when reading the video. We crossed three switches on the same geometry quartets. These were setting flow time to zero, sharing the Gaussian sample, and penalizing the interaction component of the seven-joint velocity error. We also compared independent handoffs with and without zero-time sampling. Each model used 2,500 updates. The action sampler, splits and targets were unchanged.

After the first conditioned block, Query solved 72/72 layout pairs with the three switches enabled. Disabling shared noise reduced this to 34/72. Removing either the zero-time intervention or the interaction penalty reduced it to 0/72. Independent zero-time samples reached 1/72. Parallel and Hybrid each retained 72/72 without shared noise and 48/72 without the interaction penalty. Shared noise helped the query-only route more under this protocol. We cannot attribute the complete effect to noise sharing alone.

![Training switches and fixed-weight interventions](results/casr_studies/training.png)

Reusing the initial hidden state as the query source in each of four shared rounds yielded 0.903 mrad. Recomputing the query from the current hidden state yielded 0.803 mrad. Both solved all 72 pairs. Switching the latter model to a fixed query source at inference yielded 17.993 mrad and 0/72 pairs. The reverse intervention retained 72/72 but increased error to 7.597 mrad. The direction score thus misses substantial command errors.

### Does a larger task set favor a discrete touch representation?

Our continuous baseline is a deterministic autoencoder (AE) without a KL term. We paired it with the existing temporal VQ-VAE. Both process a 32-frame history from each finger and produce eight 64-dimensional vectors per finger. They share 800 warm-up updates and the optimizer state. Both continue to step 3,000 with identical training windows and the same pixel and first-difference reconstruction losses. The discrete arm uses 64 train-initialized EMA centroids and a commitment weight of 0.25. Only the tactile vectors are quantized. Action generation remains continuous.

We froze a shared encoder per representation and seed. We then fitted the Query policy to each nonempty subset of the three published simulation tasks. All policies received the same three-dimensional task indicator and 32-dimensional proprioceptive history. They used 8,000 updates with 48 windows per task per update. Thus per-task exposure is held fixed while batch size and total compute grow with the number of tasks. For each task we compute joint RMSE over the full horizon, including all draws and seeds. For pairs we first average the two estimates that include the task. Finally we average equally over the three tasks.

| Tasks per policy | Continuous AE (mrad) | VQ-VAE (mrad) | VQ minus AE (mrad) | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 1 | 5.857 | 6.220 | 0.363 | [0.162, 0.574] |
| 2 | 5.756 | 6.182 | 0.426 | [0.166, 0.696] |
| 3 | 5.607 | 6.086 | 0.479 | [0.287, 0.670] |

The three-task difference was 0.108 mrad for drawer pulling, 0.050 for hardness sorting and 1.280 for weight sorting. Gripper opening RMSE was 0.00380 with the AE and 0.00411 with VQ, in fractions of full opening. We used 2,000 paired resamples of training seeds and whole episodes within each task. The task set was fixed and intervals are descriptive. The increase in the VQ gap from one to three tasks was 0.116 mrad [−0.059, 0.276]. A monotonic effect of task count remains unresolved.

![Task sharing and the three-task quantization gap](results/casr_studies/multitask.png)

Applying post-hoc clustering to AE vectors yielded 6.173 mrad. Taking the VQ encoder output before nearest-neighbor assignment yielded 5.551 mrad. Relative to this latter control, hard assignment increased RMSE by 0.535 mrad [0.333, 0.745]. Each control used a newly trained policy. The frozen original encoder yielded 5.829 mrad. In an exploratory control, using three task-specific encoders with a shared policy yielded 5.675 mrad for AE and 6.026 for VQ. These observations favor retaining continuous tactile vectors under this budget. Other codebook sizes were outside the study.

### Transfer to the controlled layout experiment

We next froze the shared simulation encoders and refitted the action policies to the same crossed expert commands. We recalibrated the tactile reference image and scale using training histories only. The paired score is the number of correctly matched decisions out of 72. Query and Parallel read after block 1.

| Tactile representation | Query | Parallel | Fixed loop | Refreshed loop | Query RMSE (mrad) |
|---|---:|---:|---:|---:|---:|
| Continuous AE | 72 | 72 | 72 | 72 | 0.828 |
| Post-hoc quantization | 59 | 65 | 55 | 68 | 9.061 |
| VQ before assignment | 71 | 72 | 72 | 72 | 2.591 |
| VQ with assignment | 19 | 17 | 46 | 49 | 18.076 |

![Crossed mass and layout under representation transfer](results/casr_studies/transfer.png)

The shared VQ encoders activated 64, 63 and 64 codes on the released validation tasks. Only three codes per seed occurred in all three tasks. At the first decision in the crossed task, both masses received identical sequences of 16 codes in 16, 0 and 18 of the 24 training geometries, respectively. In an exploratory intervention, refitting centroids on unlabeled crossed training vectors removed exact collisions. The VQ encoder with these new centroids yielded only 1/72 for Query but 72/72 for both Parallel and the refreshed loop. Code utilization and exact collisions alone cannot predict the action outcome.

### A sufficient pathway versus an incremental benefit

With the simulation AE, the visual control solved 0/72 pairs, while Query, Parallel and Hybrid each solved 72/72. Substituting opposite-mass touch or opposite-layout video in Query reduced the score to 0/72. Substituting proprioception retained 72/72. In Hybrid, replacing only query touch retained 72/72 and replacing direct touch yielded 0/72. The changes in MSE were 0.0007 [−0.0053, 0.0076] and 874.55 [808.81, 939.25] mrad². With this AE the refreshed loop correctly paired 48/72 after a key swap and 21/72 after a value swap. With the original encoder these scores were 0/72 and 72/72. The allocation of layout information to keys and values depends on the representation.

On the released tasks, three-task Hybrid and Parallel with continuous AE yielded 5.756 and 5.712 mrad. Their paired RMSE difference was 0.045 [−0.043, 0.128] mrad. Substituting only query touch in Hybrid changed RMSE by −0.003 [−0.010, 0.006] mrad. Replacing the direct input increased it by 1.325 [1.143, 1.507] mrad. Here the donor is the nearest training window in standardized proprioceptive history from the same task. This intervention may disturb sensor consistency. The controlled benchmark supports the sufficiency of the tactile query for direction selection. The experiments provide limited evidence of benefit in the presence of a direct tactile residual.

![Direct and query paths, with and without a tactile bypass](results/casr_studies/paths.png)

## Offline transfer of the architecture to four physical subtasks

We split complete FR3 demonstrations by episode before labeling subtask boundaries from tool position and gripper events. An input history of 32 frames and all 16 future commands had to lie in one segment. We fitted separate models per subtask on 79,082 training windows and evaluated 10,003 validation windows in total. The action policy receives no phase boundary, future trajectory, or current command. The command-hold baseline has access to the latter. The four tasks have 22, 22, 22 and 21 eligible validation episodes.

| Subtask | Command hold | Ridge | Vision | Parallel | Hybrid | Query | Fixed | Refresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unscrew and set down cap | 46.794 | 25.030 | 25.988 | 26.425 | 26.361 | 26.116 | 26.387 | 26.272 |
| Pick up and insert dropper | 18.010 | 14.103 | 15.977 | 16.259 | 16.419 | 15.917 | 16.019 | 16.077 |
| Dispense and return dropper | 14.717 | 12.403 | 14.253 | 16.020 | 16.008 | 14.742 | 14.620 | 14.383 |
| Pick and place gauze | 29.050 | 19.351 | 19.269 | 19.729 | 19.638 | 19.487 | 19.484 | 19.466 |

![Offline FR3 subtask evaluation](results/casr_studies/fr3.png)

All entries are seven-joint command RMSE in mrad. We compare non-looped readouts within the RTX 5090 cohort and loop readouts within the H20 cohort. A separately retrained H20 Query yielded 26.125, 15.998, 14.670 and 19.452 mrad. Query reduced error relative to Vision only for dropper insertion, by 0.38% [−1.22%, 1.80%]. It remained behind the proprioceptive history Ridge probe on all four subtasks. The relative effects of refreshing the query had intervals crossing zero in all four cases. These comparisons use offline segmentation and provide no evidence about autonomous phase switching, liquid transfer or closed-loop task completion. A confirmatory evaluation should freeze the configuration and use new geometries and physical rollouts.

[Aggregate files and replication guide](CASR_STUDIES.md)
