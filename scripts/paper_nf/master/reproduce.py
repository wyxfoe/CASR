"""Rebuild NF tables and plots from the public, observation-free snapshot on CPU.

Never assembles simulator requests. For checks against raw private receipts see
paper_nf.F.verify. The checks below require exact file equality, not rounded values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_nf.B.common import ADAPTIVE, check, digest, index, read, write
from . import crosscheck, figures, reference, tables


# Each archived figure has an editable source, a PDF and a preview. Private
# FR3 pixels never enter either the source tree or this process.
SOURCES = {
    "figures/success": ("4.2", "master/figures", ("figures/success.csv", "tables/main_results.csv",
                                               "tables/single_seed_reference.csv")),
    "figures/paired_lifts": ("4.3", "master/figures", ("figures/paired_lifts.csv", "tables/paired_lifts.csv",
                                                        "tables/paired_effects.csv", "tables/per_episode.csv")),
    "timeline/figures/natural_contact_timeline": ("4.4", "C/figures", ("timeline/history/case_selection.csv",
                                                                     "timeline/history/history_requests.csv.gz")),
    "timeline/figures/paired_outcomes": ("4.4", "C/figures", ("timeline/history/case_selection.csv",)),
    **{"attention/figures/"+name: ("4.5", "E/figures", ("attention/tables/attention.csv.gz",
                                                        "attention/tables/summary.csv",
                                                        "attention/tables/tokens.csv"))
       for name in ("overview", "action_maps", "spatial")},
}
FORMATS = {"svg": "editable", "pdf": "vector", "png": "preview"}


def checked_child(base, name):
    child = base / name
    check(not Path(name).is_absolute() and ".." not in Path(name).parts
          and child.resolve().is_relative_to(base.resolve()) and child.is_file(), f"bad source: {name}")
    return child


def artwork(root):
    """Map output assets to the original data, not just a rendering command."""
    for stem, (section, script, sources) in SOURCES.items():
        for ext, role in FORMATS.items():
            path = stem + "." + ext
            yield dict(section=section, figure=Path(stem).name, role=role, access="public", file=path,
                       sha256=digest(checked_child(root, path)), script="scripts/paper_nf/"+script+".py",
                       data="|".join(sources),
                       data_sha256="|".join(digest(checked_child(root, name)) for name in sources))
    private = read(root/"fr3/figure_index.csv")
    check(len(private) == 3 and {r["file"] for r in private} == {"fr3_ep195."+x for x in FORMATS},
          "expected the three ep195 formats")
    for r in private:
        sources = ("fr3/"+r["keyframes"], "fr3/"+r["media"])
        check(r["episode"] == "ep195" and r["access"] == "private" and r["split"] == "val",
              "FR3 must be the private validation demonstration")
        yield dict(section="4.2", figure="fr3_ep195", role=r["role"], access=r["access"],
                   file="D/fr3/"+r["file"], sha256=r["sha256"], script="scripts/paper_nf/D/figure.py",
                   data="|".join(sources),
                   data_sha256="|".join(digest(checked_child(root, name)) for name in sources))


def frozen_assets(root):
    records = read(root/"source_index.csv")
    index(records, "directory", "file")
    for r in records:
        item = checked_child(root, r["directory"]+"/"+r["file"])
        check(int(r["bytes"]) == item.stat().st_size and r["sha256"] == digest(item), item.name)
    for section in ("audit", "timeline/supplement", "timeline/inputs", "timeline/increment"):
        folder = root/section
        manifest = folder/"SHA256SUMS"
        check((folder/"READY").read_text().strip() == digest(manifest)+"  SHA256SUMS", section)
        for row in manifest.read_text().splitlines():
            sha, name = row.split("  ")
            check(sha == digest(checked_child(folder, name)), section+"/"+name)
    return len(records)


def compare(actual, expected):
    outputs = {p.relative_to(actual) for p in actual.rglob("*") if p.is_file()}
    reference = {p.relative_to(expected) for p in expected.rglob("*") if p.is_file()}
    check(outputs and outputs == reference, f"membership of {expected.name}: {outputs ^ reference}")
    different = [str(p) for p in sorted(outputs) if digest(actual/p) != digest(expected/p)]
    check(not different, f"mismatch under {expected.name}: {different}")
    return len(outputs)


def timeline(root, new):
    from paper_nf.C import figures as natural, report
    from paper_nf.E import figures as attention
    original = root/"timeline"
    report.build(root.parent/ADAPTIVE, original/"inputs", original/"increment",
                 new/"timeline/history", original/"supplement")
    natural.render(new/"timeline/history", new/"timeline/figures")
    attention.render(root/"attention/tables", new/"attention/figures")
    names = ("timeline/history", "timeline/figures", "attention/figures")
    return {name: compare(new/name, root/name) for name in names}


def rebuild(root, new):
    check(not new.resolve().is_relative_to(root.resolve()), "write outside the frozen packet")
    new.mkdir(parents=True, exist_ok=False)
    n = frozen_assets(root)
    tables.build(root.parent, root/"inputs", new/"tables")
    n_files = {"tables": compare(new/"tables", root/"tables")}
    figures.render(new/"tables", new/"figures")
    n_files["figures"] = compare(new/"figures", root/"figures")
    n_files.update(timeline(root, new))
    assets = list(artwork(root))
    check(len(assets) == 24, "incomplete figure index")
    write(new/"figure_index.csv", assets)
    check(digest(new/"figure_index.csv") == digest(root/"figure_index.csv"), "figure index mismatch")
    summary = reference.render(new/"tables")
    check(summary.encode() == (root/"RESULTS.md").read_bytes(), "reported numbers or formatting changed")
    evidence = crosscheck.run(root)
    check(json.loads((root/"crosscheck.json").read_text()) == evidence, "inconsistent crosscheck")
    result = dict(public_sources=n, byte_equal=n_files, assets=len(assets), independent=evidence)
    with (new/"review.json").open("x") as fd:
        json.dump(result, fd, indent=2, sort_keys=True)
        fd.write("\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(rebuild(args.root, args.out), indent=2))
