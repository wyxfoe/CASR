"""Bind each measured clock to the immutable policy and its exclusive lease."""
from pathlib import Path
import argparse
import csv
import json
from .timing import DEVICE, REVISIONS, check, digest


def index(run, name, current):
    base = run / "timing"
    known = ["V_SHORT", "NF_SHORT", "NF"] + (["NF_CUR"] if current else [])
    if current:
        check((run/"control"/"current_reference.json").is_file(), "no archived Current reference")
    check(name == Path(name).name and name.endswith(".csv"), "index name")
    windows, rows = [], []
    for mode in known:
        folder = base / "recog07" / (mode+"_s0")
        packet = folder / "timing.json"
        proof = json.loads((folder/"cohort.json").read_text())
        raw = json.loads(packet.read_text())
        key = proof["lease"]
        lease = run / "control" / "verified_clocks" / "leases" / key
        check(key == Path(key).name and key.startswith("time_"+mode)
              and (lease/"exitcode").read_text().strip() == "0"
              and (lease/"identity").read_text().split()[:2] == [proof["revision"],proof["package"]]
              and proof["mode"] == mode and proof["worker"] == REVISIONS[mode][1]
              and proof["raw_sha256"] == digest(packet) and proof["exact_replay"]
              and raw["mode"] == mode and proof["actual_device"] == raw["environment"]["uuid_sha256"] == DEVICE,
              "clock lease provenance")
        low, high = raw["started_ns"], raw["ended_ns"]
        check(low < high and all(low >= b or high <= a for a,b in windows), "shared time on one device")
        windows.append((low,high))
        rows.append((mode,packet.relative_to(base),digest(packet),1))
    with (base/name).open("x",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["mode","path","sha256","exclusive"])
        w.writerows(rows)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("name")
    cli.add_argument("--current",action="store_true")
    index(**vars(cli.parse_args()))
