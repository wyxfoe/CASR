"""Only the 12 NF no-choice episodes. Extend pixel coverage without assigning a choice."""
from __future__ import annotations

import argparse
from pathlib import Path

from .extract import geometry_for_clip
from .frozen import Final, check, digest, identity, number, seal, verified, verify_requests, write


def missing(final):
    keys = [k for k, e in sorted(final.episodes.items())
            if k[2] == "NF" and e["selection"] == "none" and not e["selection_request_t"]]
    check(len(keys) == 12 and sum(k[0] < 9100 for k in keys) == 2
          and all(not final.annotations[k] for k in keys), "wrong no-choice set")
    return keys


def scene_path(root, k):
    scene, seed, mode = k
    parent = root / f"{mode}_s{seed}" / str(scene)
    check((parent / "READY").is_file(), f"unsealed scene {k}")
    return parent / "rawscene"


def annotate(folder, e, key):
    check(e["mode"] == "NF" and e["selection"] == "none" and not e["selection_request_t"],
          "increment is limited to NF without a choice")
    return measure_positions(folder, e, key, "no_choice", range(0, int(e["steps"]), 4))


def measure_positions(folder, e, key, phase, times):
    """Verify the whole request clock, then measure just the specified issued requests."""
    import cv2
    import numpy as np
    import adaptive_tac_visibility as original
    from recog07_freeze_rollout_io import SHAPES

    cv2.setNumThreads(1)
    receipt = verified(folder / "completed.json", e["receipt_sha256"])
    check(identity(receipt) == identity(e) and receipt["official_valid"] and receipt["archive_complete"]
          and str(receipt["success"]) == e["success"] and receipt["steps"] == int(e["steps"]), "wrong raw episode")
    check(receipt["group"] == e["queue"] and receipt["consumed"] and not receipt["gaps"]
          and receipt["checkpoint_sha256"] == e["checkpoint_sha256"], "receipt mismatch")
    hashes = receipt["sha256"]
    check(hashes["trajectory.npz"] == e["trajectory_sha256"], "wrong trajectory digest")
    requests = verified(folder / "requests.json", hashes["requests.json"])
    verify_requests(e, requests)
    steps, slot = int(e["steps"]), int(e["target_slot"])
    # Only the two camera files are needed. Keep the original native byte layout.
    images = {}
    for name in original.CAMERAS:
        path = f"raw/{name}.rgb"
        raw = folder / path
        shape = (steps + 1, *SHAPES[name])
        check(not raw.is_symlink() and raw.stat().st_size == int(np.prod(shape))
              and digest(raw) == hashes[path], f"camera checksum {key}/{name}")
        images[name] = np.memmap(raw, mode="r", dtype=np.uint8, shape=shape)
    fk = geometry_for_clip(folder, hashes, images["agentview"][0], steps, slot)
    check(receipt["layout"]["target_slot"] == slot, "slot disagreement")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        xyz = trajectory["objects"][:steps, 1, :3].astype(float)
    cue = f"position_s{slot}"
    frames = {}

    def measure(i):
        if i not in frames:
            rgb = {name: images[name][i] for name in original.CAMERAS}
            values = original.classify_frame(fk, i, rgb, ())
            row = dict(key=key, frame=i)
            for name, label in zip(original.CAMERAS, ("agent", "wrist")):
                status, native, policy, reason = values[name][cue][:4]
                row.update({label: status, label + "_native": native, label + "_policy": policy,
                            label + "_reason": reason})
            row["either"] = original.binocular(row["agent"], row["wrist"])
            frames[i] = row
        return frames[i]["either"]

    # The original wrapper ends at a selection. Never impute a selection for these rows.
    read_t = number(e["first_fusion_read_t"])
    records = []
    for t in times:
        req = requests[t // 4]
        check(req["t"] == t, "not an issued request")
        past = sorted({j for j in req["history_source_indices"] if j < t})
        current = measure(t)
        seen = [i for i in past if current == 0 and measure(i) == 1]
        unknown = [i for i in past if current == 0 and measure(i) == -1]
        available = True if seen else False if current == 0 and past and not unknown else None
        records.append(dict(key=key, queue=e["queue"], mode=e["mode"], scene=e["scene"], seed=e["seed"],
                            phase=phase, selection_request=False, t=t, current=current,
                            hidden_both=current == 0, past=past, visible_past=seen, unknown_past=unknown,
                            history_supplies_position=available, at_or_after_read=None if read_t is None else t >= read_t,
                            displacement_mm=[float(np.linalg.norm(xyz[t] - xyz[i]) * 1000) for i in seen]))
    audit = dict(key=key, scene=e["scene"], seed=e["seed"], target_slot=slot, requests=len(requests),
                 frames_annotated=len(frames), registration_valid=fk["reg_valid"], fk_um=fk["fk_um"],
                 reprojection_mm=fk["reproj_max_mm"], receipt_sha256=e["receipt_sha256"],
                 requests_sha256=hashes["requests.json"], trajectory_sha256=hashes["trajectory.npz"])
    return audit, [frames[i] for i in sorted(frames)], records


def run(source, raw_root, out, manifest=None):
    final = Final(source)
    folders = {k: scene_path(raw_root, k) for k in missing(final)}
    if manifest:
        expected = [[r["seed"], r["scene"], r["archive"], r["archive_sha256"]]
                    for r in (final.archive[k] for k in folders)]
        entries = [line.split("\t") for line in manifest.read_text().splitlines()]
        check(sorted(expected) == sorted(entries), "archive list differs from final release")
    audits, views, records = [], [], []
    for k, folder in folders.items():
        audit, seen, observations = annotate(folder, final.episodes[k], final.archive[k]["key"])
        audits.append(audit)
        views.extend(seen)
        records.extend(observations)
        print(f"{audit['key']} {len(observations)} requests, {len(seen)} frames", flush=True)
    out.mkdir(parents=True)
    write(out / "no_choice_audit.csv", audits)
    write(out / "no_choice_views.csv.gz", views)
    write(out / "no_choice_visibility.csv.gz", records)
    seal(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "raw-root", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="optional four-column archive manifest")
    run(**vars(parser.parse_args()))
