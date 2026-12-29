# Independent CPU checks for Figure 6

The [release notes](../../../docs/results/fig6_20261230_031417/README.md) distinguish the preselected study from the available evidence. The [reproduction guide](../../../docs/results/fig6_20261230_031417/REPRODUCE.md) gives commands for the private source package and the image-free public preview. Run all checks on a non-L20 CPU with CUDA explicitly hidden.

| Entry | Input and output |
|---|---|
| `sources` | Cross-checks pinned source trees, historical file hashes, training and deployment records, sustained force, image clocks, original PRNG draws, commands, and the selected requests |
| `observations` | Recomputes pixel preprocessing and camera projection. Checks PNG bytes, masks, blind object stability, packet provenance and missing modalities |
| `readouts` | Recomputes the historical, current and available tactile reads from projections with FP64 einsum and logaddexp. Checks individual heads against the long table, native residuals, gates and component bounds |
| `contrasts` | Computes conditional distributions, TV by probability overlap, directional changes, denominators and nested means independently of the renderer |
| `audit` | Joins all frozen keys and compares every eligible numerical export with the independent calculation. Writes checksums only after validation |
| `artwork` | Checks the default physical page size, text, embedded images, editable groups, discrete cell colours, overlays, compact drawing data and links to source files |
| `preview` | Produces a labeled source-only SVG from the aggregate tables. Refuses data outside this unpaired release |
| `release` | Prepares this reviewed release's readme, local indices, empty invocation history and compact edition. Stops if the complete-key set differs |
| `bundle` | Refuses unlisted files, nonlocal links and symbolic links. Builds the manifests and archives and tests fresh CPU redraws |

## Assemble an authorized private release

Use a fresh, access-restricted directory. Set ROOT to the source package name and EDIT to the edit package name under the private delivery directory. Never put those directories under version control. A source assembly must already contain the four CSVs in `00_index/reference`, the verified original and packet directories, calibration, projections, and all input and replay ledgers. Supply the independent source report in `06_data/independent/sources`. The programs read files locally.

```sh
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B scripts/fig6/render/build.py --root "$ROOT"
python3 -B -m scripts.fig6.verify.audit --root "$ROOT" --out "$ROOT/06_data/independent/analysis"
python3 -B -m scripts.fig6.verify.artwork --root "$ROOT" --out "$ROOT/06_data/independent/artwork.json"
python3 -B -m scripts.fig6.verify.release --source "$ROOT" --edit "$EDIT"
python3 -B -m scripts.fig6.verify.bundle pack "$EDIT"
python3 -B -m scripts.fig6.verify.bundle pack "$ROOT"
```

Check an existing package with `bundle check`. For a full acceptance test, use a clean interpreter with the locked drawing libraries installed outside the user site. The test runs the redraw in a fresh home directory with no user packages or project path. The final argument is the **full** reference directory for both tests. Choose two new test directories.

```sh
python3 -B -m scripts.fig6.verify.bundle roundtrip "$EDIT.zip" "$TEST_EDIT" "$ROOT"
python3 -B -m scripts.fig6.verify.bundle roundtrip "$ROOT.zip" "$TEST_SOURCE" "$ROOT"
```

The two ZIPs are private and carry no policy weights. Changing the evidence set requires a new report, newly reviewed coverage declarations and a fresh assembly. The supplied public preview and release packaging describe the actual archived cases only.
