# Frozen display and comparison rules

The display scale is fixed using all eligible main estimates before selecting pages.
Use the maximum single cell in either visual bank across all available jobs,
including previews with the exact four required positions. Round upward to the next
multiple of 0.5%, starting at zero. The sequential palette uses square-root spacing
for colour only. Labels and tables retain the original units. For differences use
the largest absolute paired cell difference rounded up the same way in percentage
points, with symmetric linear limits. If all differences are zero use ±0.5 pp.
If there are no matched cells, no difference scale is published. Use 65% opacity
on the full 4 × 4 support for both maps. A display edit may expand a range but
may never clip data or change an individual panel's scale.

The default early and late reference frames are 27 and 43. Each is shared across
all three eight-position windows in its own slot. The base image is never a current
observation for either historical slot. Crop and reference changes affect the display
only. The object analysis remains tied to the independently annotated frame 27.
All row, column, frame, token and action indices start at zero.

The primary mean averages the first four predicted positions, 8 heads and all
20 evaluations equally. Extra views use only evaluation zero with positions 0–3,
or all 20 evaluations with positions 0–15. The last view requires all positions.
A four-position trace is shown separately as a preview. Only two complete verified
keys with a reproduced original and identical public input and noise hashes can
contribute to paired estimates. Unavailable weights never become zeros.

E is the sum of the external early slot in the shared 64-key distribution.
Directional differences are always CASR minus Vision. The main contrast is
the change from t = 48 to t = 52. The t = 56 contrast is reported separately.
For each paired metric, average sources within each scene and training seed,
then seeds within scene, then scenes with equal weight. Count each trajectory
once. Report signed differences and counts, not inferential tests. Conditional
early-slot metrics require a mass above 1e-12 for each model. If there are no
complete paired changes, show their zero denominator and a separate description
of source-only movements, without comparing independent rollouts.
