"""Check sealed control receipts and reduce three object lift clocks per Recog episode."""

import argparse
import json
from pathlib import Path

from .common import ADAPTIVE, KEY, bit, check, digest, index, read, release, verify_inputs, write

CAPS = ("cap_smooth", "cap_horizontal", "cap_crosshatch")


def extract(results, run, out):
    verify_inputs(results)
    packet = results / ADAPTIVE
    final = run / "control/live_final"
    snapshot = json.loads((final / "snapshot.json").read_bytes())
    check(snapshot == json.loads((packet / "checks/snapshot.json").read_bytes()), "not the final snapshot")
    hashes = {path.removeprefix("./"): sha for sha, path in
              (line.split("  ") for line in (final / "SHA256SUMS").read_text().splitlines())}
    ledger = index((r for r in read(packet / "data/ledger.csv") if r["kind"] == "rollout"), *KEY)
    rows = index(read(packet / "data/episodes.csv"), *KEY)
    check(len(rows) == 660 and rows.keys() == ledger.keys(), "sealed ledger mismatch")
    clocks = []
    for key, e in sorted(rows.items()):
        queue, scene, seed, mode = key
        entry = ledger[key]
        book = entry["book"]
        checked = {}
        for folder in ("receipts", "media"):
            name = f"{folder}/{book}.json"
            check(digest(final / name) == hashes[name], f"{book} {folder} digest")
            checked[folder] = json.loads((final / name).read_bytes())
        check(hashes[f"receipts/{book}.json"] == entry["control_sha256"], f"{book} control")
        check(all(checked["media"][k] == e[k] for k in ("receipt_sha256", "score_sha256")),
              f"{book} media")
        path = run / "media" / e["task"] / f"{mode}_s{seed}" / scene / "score.json"
        check(digest(path) == e["score_sha256"], f"{book} score digest")
        score = json.loads(path.read_bytes())
        for record in (checked["receipts"], score.get("episode", score)):
            for field in ("scene", "task", "seed", "mode", "checkpoint_sha256", "revision",
                          "success", "steps", "reason"):
                check(str(record[field]) == e[field], f"{book} {field}")
        if queue == "U1":
            check(all(str(score[k]) == e[k] for k in ("first_correct", "strict_all", "choice", "goal")),
                  f"{book} U1")
            continue
        check(score["official_valid"] and checked["receipts"]["official_valid"]
              and score["episode"]["group"] == queue, f"{book} invalid Recog record")
        lifts = {o["cap"]: o["lift_i"] for o in score["objects"]}
        check(len(score["objects"]) == 3 and set(lifts) == set(CAPS), f"{book} objects")
        check(int(lifts["cap_horizontal"] is not None) == bit(e["correct_lift"]), f"{book} lift")
        clocks.append({k: e[k] for k in (*KEY, "score_sha256")} | {k: lifts[k] for k in CAPS})
    check(len(clocks) == 600, "incomplete object clocks")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "object_lifts.csv", clocks)
    release(out, dict(snapshot=snapshot, control_receipts=len(rows), media_receipts=len(rows),
                      score_files=len(rows), object_lifts=len(clocks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("docs/results"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extract(args.results, args.run, args.out)
