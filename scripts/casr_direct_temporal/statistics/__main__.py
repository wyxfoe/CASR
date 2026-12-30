"""Build all complete-matrix tables offline, using NumPy and the Python standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:  # Standalone directory in a lightweight package
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent))
    __package__ = here.name

from .estimates import BOOTSTRAP_SEED, REPETITIONS, sampling_plan, save_draws
from .paired import paired
from .paper import render
from .records import (HISTORICAL, MODES, SCENES, SEEDS, fresh, load_records, require,
                      save_json, sha256, write)
from .resets import load_resets
from .summaries import summarize
from .workbook import workbook


def build(episodes, out, *, models=None, renderers=None, resets=None, draws_out=None, historical_only=False):
    modes = HISTORICAL if historical_only else MODES
    data = load_records(episodes, modes, models, renderers)
    physical = load_resets(resets, modes, data)
    if draws_out:
        require(not draws_out.exists(), "Bootstrap index file already exists")
    out = fresh(out)
    tables = summarize(data, modes)
    contrasts = paired(data, modes, physical)
    tables["bootstrap_summary"].extend(contrasts.pop("bootstrap_summary"))
    tables.update(contrasts)
    render(out, tables, historical_only)
    for name, rows in tables.items():
        write(out / f"{name}.csv", rows)
    workbook(out / "table3.xlsx", tables)
    if draws_out:
        save_draws(draws_out)
    inputs = dict(episodes=episodes, models=models, renderers=renderers, resets=resets)
    meta = dict(
        task="recog07", historical_only=historical_only, n_episodes=len(data),
        n_model_keys=len({k[:2] for k in data}), modes=modes, scenes=SCENES, seeds=SEEDS,
        numerator="native verdict or correct lift", denominator="all verified terminals, including timeouts",
        placement="success among correctly lifted trials",
        main_sign="variant minus intact long, percentage points",
        contrast="A-B or (A-B)-(C-D) in displayed arm order",
        strict="same canonicalized reset and initial joint, object, destination hashes",
        paired_by=["scene", "seed"], cluster="scene", resamples=REPETITIONS,
        bootstrap_seed=BOOTSTRAP_SEED, generator="numpy.PCG64, int64 indices into scenes",
        percentile=[2.5, 97.5], quantile_method="linear", numpy=np.__version__,
        index_sha256=hashlib.sha256(sampling_plan()[0].astype("<i8").tobytes()).hexdigest(),
        inputs_sha256={k: sha256(p) for k, p in inputs.items() if p},
        rendered_device_bound=all(r["renderer"] != "unknown" for r in data.values()),
        numeric_reset_evidence=bool(physical), model_ledger_checked=bool(models),
        row_counts={k: len(v) for k, v in tables.items()},
    )
    save_json(out / "statistics_manifest.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True, type=Path, help="Consolidated per_episode.csv")
    parser.add_argument("--models", type=Path, help="If supplied, validate model and deployment digests")
    parser.add_argument("--renderers", type=Path, help="Per-key hardware labels and receipt digests")
    parser.add_argument("--resets", type=Path, help="Optional public reset_inputs.csv or private reset_evidence.csv")
    parser.add_argument("--draws-out", type=Path, help="Optional private NPZ for exactly one common index matrix")
    parser.add_argument("--historical-only", action="store_true", help="Require only the ten archived modes")
    parser.add_argument("--out", required=True, type=Path, help="New, empty output folder")
    result = build(**vars(parser.parse_args()))
    print(json.dumps({k: result[k] for k in ("n_model_keys", "n_episodes", "historical_only",
          "rendered_device_bound", "index_sha256", "row_counts")}, sort_keys=True))


if __name__ == "__main__":
    main()
