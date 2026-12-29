"""Reconstruct only named natural NF requests from a sealed lossless Recog 07 archive."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.adaptive_plan import read, require, sha
from .evidence import (INPUTS, OUTPUTS, PACKAGE, REVISION, RUN, SELECTION, seal,
                       validate_ticks, verify, verify_list)

# Pin the terminal indexes, including their receipt, deployment and source hashes.
PUBLIC = "8133c5839913ea72c7b93d7fb17df68a816496ba06b3aa7baac86c381188275b"
LIVE = "f2f7b43eb03b94b23d7be3548b18569bbae12633636f72e653072c3a334ad85a"


def row(data, name, **match):
    with (data / name).open(encoding="utf-8", newline="") as f:
        found, = (r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in match.items()))
    return found


def terminal(public, live, folder):
    from adaptive_tac_archive import GATES, official
    from recog07_freeze_rollout_io import hashes

    require((folder.parent / "READY").is_file(), "wait for the raw archive READY marker")
    require(sha(public / "SHA256SUMS") == PUBLIC and sha(live / "SHA256SUMS") == LIVE,
            "expected the sealed final snapshot")
    data = public / "data"
    verify_list(public, "SHA256SUMS", ["checks/snapshot.json", "data/sources.json",
                "data/episodes.csv", "data/archive_index.csv", "data/models.csv", "data/deployment.csv"])
    require(sha(live / "snapshot.json") == sha(public / "checks/snapshot.json")
            and read(data / "sources.json")["deploy"] == dict(revision=REVISION, package_sha256=PACKAGE),
            "snapshot or deployment identity")
    c = read(folder / "completed.json")
    key = dict(task="recog07", mode="NF", seed=c["seed"])
    scene = c["scene"]
    idx = row(data, "archive_index.csv", **key, scene=scene)
    ep = row(data, "episodes.csv", **key, scene=scene)
    model = row(data, "models.csv", **key)
    deploy = row(data, "deployment.csv", **key)
    sub = [f'{label}/{idx["key"]}.json' for label in ("receipts", "media")]
    verify_list(live, "SHA256SUMS", sub)
    receipt, media = (read(live / name) for name in sub)
    require(receipt["ok"] and c == {k: v for k, v in receipt.items() if k not in ("ok", "out")}
            and c["consumed"] and c["archive_complete"] and c["official_valid"] and not c["gaps"]
            and c["gate_order"] == list(GATES)
            and c["revision"] == ep["revision"] == deploy["revision"] == REVISION
            and c["checkpoint_sha256"] == idx["checkpoint_sha256"] == ep["checkpoint_sha256"]
            == model["checkpoint_sha256"] and deploy["status"] == "valid"
            and model["updates"] == "8000" and c["dispatched"]["run_id"] == RUN,
            "inconsistent terminal identity")
    digests = hashes(folder)
    require(len(digests) == int(idx["member_count"]) and digests.pop("completed.json")
            == idx["receipt_sha256"] == ep["receipt_sha256"] == media["receipt_sha256"]
            and digests == c["sha256"] and digests["trajectory.npz"] == ep["trajectory_sha256"]
            and media["archive_sha256"] == idx["archive_sha256"], "archive identity or members")
    archive = folder.parent / Path(idx["archive"]).name
    if archive.exists():
        require(sha(archive) == idx["archive_sha256"], "changed compressed archive")
    result = official(read(folder / "results.json"), c)
    require(result["steps"] == c["steps"] == int(ep["steps"])
            and result["success"] is c["success"] and str(c["success"]) == ep["success"],
            "official verdict mismatch")
    return c, dict(key=idx["key"], scene=scene, steps=c["steps"], **key, run=RUN,
                   revision=REVISION, archive_sha256=idx["archive_sha256"],
                   receipt_sha256=idx["receipt_sha256"], checkpoint_sha256=model["checkpoint_sha256"],
                   train_receipt_sha256=model["receipt_sha256"], deploy_sha256=deploy["sha256"],
                   config_hash=ep["config_hash"], cache_sha256=model["cache_sha256"])


def prepare(public, live, folder, selection, out):
    import adaptive_client as wire
    import adaptive_sensors as sensors
    import tacmind_rollout
    import recog07_freeze_rollout_io as frames
    from adaptive_tac_archive import check_plans

    require(not out.exists(), "use a new private output directory")
    cv2.setNumThreads(1)
    c, meta = terminal(public, live, folder)
    require(c["seed"] == 1 and c["group"] == "T2" and sha(selection) == SELECTION,
            "expected the frozen T2 NF seed 1 selection")
    with selection.open(encoding="utf-8", newline="") as f:
        selected = [r for r in csv.DictReader(f) if r["scene"] == str(c["scene"])]
    validate_ticks(c["scene"], [int(r["request_t"]) for r in selected])
    for module in (wire, sensors, tacmind_rollout, frames):
        require(sha(module.__file__) == c["code_sha256"][module.__name__],
                "unexpected preprocessing source " + module.__name__)
    raw = frames.raw_arrays(folder, c["frames"])
    index = read(folder / "frames.json")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        records = check_plans(folder, c, z, c["steps"])
        joints = z["joints"]
    with np.load(folder / "plans.npz", allow_pickle=False) as z:
        plans = {k: z[k] for k in OUTPUTS}

    def observed(i):
        pixels = {k: x[i].copy() for k, x in raw.items()}
        require(index[i]["t"] == i and index[i]["scene_seed"] == c["scene"]
                and index[i]["sha256"] == {k: frames.sha_array(x) for k, x in pixels.items()},
                "bad raw frame or clock")
        return tacmind_rollout.preprocess(frames.observation(joints[i], pixels))

    out.mkdir(mode=0o700, parents=True)
    requests = []
    for item in selected:
        t = int(item["request_t"])
        r = records[t]
        require(item["key"] == meta["key"] and item["archive_sha256"] == meta["archive_sha256"]
                and all(item[k] == r[k] for k in ("checkpoint_sha256", "noise_sha256", "prediction_sha256")),
                "selection differs from archived request")
        packed = sensors.pack_history([observed(i) for i in range(max(0, t - 31), t + 1)])
        # No previous packet is needed: the transport caches only exact RGB duplicates.
        header, values, _ = wire.encode_packet(packed, "NF", set())
        packet, _ = wire.decode_packet(header, values, "NF", {})
        verify(packet, INPUTS, r["input_sha256"])
        reply = {k: v[t // 4] for k, v in plans.items()}
        hashes = dict(noise=r["noise_sha256"], target=r["prediction_sha256"], gates=r["gates_sha256"])
        verify(reply, OUTPUTS, hashes)
        np.savez_compressed(out / f"t{t:03}.npz", **packet, **reply)
        requests.append(dict(t=t, executed=r["executed"], history=r["history_source_indices"],
                             touch=r["touch_indices"], inputs=r["input_sha256"], outputs=hashes))
    seal(out, dict(meta, kind="NF packets", requests=requests, selection_sha256=SELECTION))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("public", "live", "raw", "selection", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.public, args.live, args.raw, args.selection, args.out)
