"""Publish only the designated light evidence from independently sealed work areas."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_nf.B.common import check, digest, write

# Explicit releases. Private frames, individual per-head dumps, tensors and packet
# archives never enter the public tree. A PDF or SVG with raw data stays private too.
SUPPORT = {
    "A/external": ("external", "checkpoint_manifest.csv eligibility.csv main_results.csv per_episode.csv README.md"),
    "A/legacy_t1": ("external/legacy", "per_episode.csv probe_events.csv source.json summary.csv README.md"),
    "C/inputs": ("timeline/inputs", "diagnostic_hashes.csv request_audit.csv video_review.csv views.csv.gz SHA256SUMS READY"),
    "C/increment": ("timeline/increment", "no_choice_audit.csv no_choice_views.csv.gz no_choice_visibility.csv.gz SHA256SUMS READY"),
    "C/requests": ("timeline/requests", "representative_requests.csv README.md SHA256SUMS READY"),
    "D/guide": ("guide", "EFFICIENCY.md FR3.md REPRODUCE.md VERIFY.json timing_inventory.csv"),
    "D/fr3": ("fr3", "fr3_keyframes.csv fr3_checks.json fr3_media.csv figure_index.csv"),
    "D/timing": ("timing", "efficiency.csv timing_checks.json timing_sources.csv READY SHA256SUMS"),
    "E/summary": ("attention/summary", "README.md REPRODUCE.md crosscheck.json"),
    "E/heads": ("attention/heads", "issued_by_head.csv manifest.json"),
    "E/tables": ("attention/tables", "attention.csv.gz checks.csv manifest.json sources.csv summary.csv tokens.csv READY"),
    "E/figures": ("attention/figures", "READY manifest.json " + " ".join(
        f"{name}.{ext}" for name in ("overview", "action_maps", "spatial") for ext in ("png", "pdf", "svg"))),
}


def sealed(source):
    name = "SHA256SUMS" if (source / "SHA256SUMS").is_file() else "manifest.json"
    sums = source / name
    ready = source / "READY"
    check(digest(sums) in ready.read_text(), f"invalid seal in {source.name}")
    if name == "SHA256SUMS":
        data = {}
        for line in sums.read_text().splitlines():
            sha, file = line.split(maxsplit=1)
            check(file not in data, source.name)
            data[file] = sha
    else:
        data = json.loads(sums.read_text())["files"]
    for file, sha in data.items():
        path = source / file
        check(path.resolve().is_relative_to(source.resolve()) and
              path.is_file() and digest(path) == sha, f"package checksum {file}")
    return {**data, name: digest(sums), "READY": digest(ready)}


def store(source, dest, names):
    hashes = sealed(source)
    for name in names.split():
        file = source / name
        out = dest / name
        check(name in hashes and out.name == name and file.stat().st_size <= 3*1024**2, f"check size or entry {name}")
        check(not file.is_symlink(), "symlink")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            f.write(file.read_bytes())
        check(digest(out) == hashes[name], name)
        yield dict(file=name, bytes=out.stat().st_size, sha256=hashes[name])


def support(run, out):
    check(not out.exists(), "new light material root required")
    index = []
    for raw, (target, names) in SUPPORT.items():
        for r in store(run / raw, out / target, names):
            index.append(dict(source=raw, directory=target, **r))
    write(out / "source_index.csv", index)
    print("Copied", len(index), "frozen lightweight inputs, summaries and visualizations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    support(**vars(p.parse_args()))
