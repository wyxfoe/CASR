"""Incremental CPU visibility for already completed new ACT terminals. Never issues a job."""
from __future__ import annotations

import argparse
from pathlib import Path

from collect import output_path
from inventory import check, digest, files_ok, read, rows


def verify(job, folder, media):
    meta = read(folder / "READY")
    files_ok(folder, meta, ("requests.csv", "summary.json", "actions.csv", "events.json"))
    s = read(folder / "summary.json")
    check(s["history"] == "not_applicable" and
          all(s[k] == job[k] for k in ("seed", "scene", "checkpoint_sha256", "group", "mode")),
          job["book"] + " identity")
    check(s["score_sha256"] == digest(media / "score.json"), job["book"] + " score")
    reqs = rows(folder / "requests.csv")
    acts = rows(folder / "actions.csv")
    check([int(r["action_t"]) for r in acts] == list(range(s["steps"])) and
          [int(r["t"]) for r in reqs] == list(range(0, s["steps"], 4)), job["book"] + " steps")
    check(sum(int(r["executed"]) for r in reqs) == s["steps"], "action coverage")
    return s


def prepare(plan, ext, out, first=None, partial=False):
    from paper_nf.A.visibility import export
    done = 0
    jobs = read(plan)["allowed"]
    out.mkdir(parents=True, exist_ok=True)
    for i, job in enumerate(jobs):
        media = ext / "media" / job["book"]
        if partial and not (media / "READY").exists():
            continue
        target = first if i == 0 and first is not None else out / job["book"]
        if not (target / "READY").exists():
            check(not target.exists() and target != first, job["book"] + " inspect partial output")
            export(ext / output_path(job), media, target)
        s = verify(job, target, media)
        print("ACT_VIEWS", i+1, job["book"], s["all_requests"], flush=True)
        done += 1
    check(partial or done == len(jobs) == 55, "incomplete current views")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "ext", "out", "first"):
        p.add_argument("--"+arg, type=Path, required=arg != "first")
    p.add_argument("--partial", action="store_true")
    prepare(**vars(p.parse_args()))
