# Does contact improve the choice of visual evidence during action generation?

Working manuscript section. This section reports validation experiments. The test partition remains sealed.

## Hypothesis

A tactile measurement taken after the camera last observed a scene may determine which part of that scene matters. We ask whether allowing this measurement to change the video query improves the generated joint trajectory when the same measurement is already available through a direct residual.

## Comparison

For a noisy action chunk \(x_\tau\), the four-block flow transformer forms action tokens \(H\). Let \(U=\mathrm{LN}(H)\), \(T=\mathrm{Attn}(U,Z,Z)\) be the tactile readout, and \(M\) the video memory. We compare two queries

\[
Q_p=\mathrm{LN}(U), \qquad Q_h=\mathrm{LN}(U+T).
\]

In both cases the readout is \(\mathrm{Attn}(Q,M,M)+gT\), followed by the same feed-forward layer and projection. The direct tactile gate \(g\) is learned in both variants. Shared noise, matched initial weights and paired episode splits make the comparison sensitive to the contribution of query modulation.

For mechanism testing we hold the video, proprioception and initial noise fixed. We replace the tactile stream used to construct \(Q\) and preserve the native direct residual. A complementary intervention replaces the residual stream and keeps native touch in the query. Subsequent action states are allowed to evolve under the chosen intervention. The parallel model provides a structural null for the query intervention.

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

## Next experiment

Cross object mass with a physical exchange of plate positions in each geometry. Reuse a pre-contact clip across masses, and keep tactile history and proprioception fixed across layouts at handoff. The model must select a different direction for the same mass when only the remembered layout changes. Evaluate the first 16 commanded joint targets before the robot's motion reveals its destination. Keep an entire geometry and its four conditions together when splitting or resampling.
