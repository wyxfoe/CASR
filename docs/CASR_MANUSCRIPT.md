# Does contact improve the choice of visual evidence during action generation?

Working manuscript section. This section reports validation experiments. The test partition remains sealed.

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

Only three validation geometries were available. Their four conditions share pre-contact observations, and predictions within a group share sampler noise. The paired condition changes both flow-time sampling and the interaction penalty. Their individual contributions remain unidentified. Also, offline expert histories cannot establish closed-loop success. A confirmatory study should isolate the training components and evaluate a frozen configuration on new geometries.

[Per-arm results and training seeds](results/casr_crossed/results.csv) · [Paired training](results/casr_crossed/factorial.json) · [Standard flow matching](results/casr_crossed/fm.json) · [Visual interventions](results/casr_crossed/localization.json)
