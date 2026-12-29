"""Cross-check the sanitized raw audit and master exports without private storage access."""

from collections import Counter, defaultdict
import hashlib
import math
import struct

from .common import (ALL, HISTORY, NA, NEW, NF, PAPER, SCENES, T, U, digest, dp_noise,
                     expect, flag, index, read, require, sha, write)
from .history import episodes
from .receipts import EXTRAS, MISSING, integer, key, public
from .sim import CONTROLS

MEASURES = ("joint_linf_mrad", "target_xyz_mm", "target_rotation_mrad", "max_object_xyz_mm")


def snapshot(folder):
    sealed = ("archive_gaps.csv", "archive_summary.json", "native_checks.csv",
              "new_episodes.csv", "sim_reset_pairs.csv")
    content = "".join(f"{digest(folder/name)}  {name}\n" for name in sorted(sealed))
    require((folder/"archive_SHA256SUMS").read_text(encoding="ascii") == content, "archive checksums differ")
    checks = index(read(folder/"native_checks.csv"), key)
    new = index(read(folder/"new_episodes.csv"), key)
    require(new == {k: v for k, v in checks.items() if k in NEW}, "supplement differs from native evidence")
    return list(new.values()), checks, read(folder/"sim_reset_pairs.csv")


def recheck_noise(k, audit, ticks):
    if k[1] != "diffusion":
        expect(audit, noise_seed0=NA, noise_requests="0", noise_sha256=NA)
        return
    stream = [dp_noise(k[0], k[3], t) for t in ticks]
    digest = hashlib.sha256(b"".join(struct.pack("<I", n) for n in stream)).hexdigest()
    expect(audit, noise_seed0=str(stream[0]), noise_requests=str(len(ticks)), noise_sha256=digest)


def recheck_outcome(k, proof, r):
    task, method, seed, scene = k
    uni = task == U
    n = r["steps"]
    stride = 8 if uni else 4
    ticks = range(0, n, stride)
    expect(proof, frames=str(n+1), requests=str(len(ticks)), prefix_start=str(int(method == "diffusion")),
           prefix_length=str(stride))
    if k in NEW or uni and method in ("act", "diffusion"):
        expect(proof, requests_checked=str(len(ticks)))
    recheck_noise(k, proof, ticks)
    for name in ("initial_pose_sha256", "native_sha256", "trajectory_sha256", "reset_sha256"):
        sha(proof[name])
    require(proof["decoded_frames"] in {NA, str(n+1)} and (r["video"] != NA or proof["decoded_frames"] == NA),
            "invalid movie frame count")
    if uni:
        expect(proof, goal="orange" if r["choice"] == "rough" else "green", target_lift_i=NA)
        require(r["choice"] in {"rough", "plain"}, "missing checked material")
        stages = {"success"} if r["success"] else {"other_pad_pose_reached", "no_valid_pad_pose"}
        details = ({"above_or_near_target_without_valid_pose", "ended_closer_to_other_pad", "outside_target_xy"}
                   if proof.get("stage") == "no_valid_pad_pose" else {proof.get("stage")})
        require(proof.get("diagnostic") in details, "wrong material diagnostic")
    else:
        require(r["permutation"] != NA and r["target_slot"] != NA and r["correct_lift"] != NA
                and 0 <= float(proof["reset_linf_mm"]) <= .1, "incomplete Recog auxiliary status")
        lift = proof["target_lift_i"]
        require((lift == NA and not r["correct_lift"]) or (r["correct_lift"] and 1 <= integer(lift) <= n-2),
                "Recog lift timestamp")
        stages = {"success" if r["success"] else "lift_not_completed" if r["correct_lift"] else "no_correct_lift"}
        require(proof.get("diagnostic") == proof.get("stage"), "wrong Recog diagnostic")
    if "stage" in proof:
        require(proof["stage"] in stages, f"wrong stage {k}")
    if k in NEW:
        for f in ("manifest_sha256", "completed_sha256", "job_sha256"):
            sha(proof[f])
        if r["archive_ok"] == 1:
            expect(proof, decoded_frames=str(n+1), video_decodable="1",
                   video=f'media/{r["source_id"]}/video.mp4')
            for f in ("score_sha256", "summary_sha256", "ready_sha256", "video_sha256"):
                sha(proof[f])
            if uni:
                expect(proof, native_decoded_frames=str(n), sensor_evidence="zip_sha256")
                sha(proof["native_video_sha256"])
            else:
                require(proof["sensor_evidence"] in {"packed_streams", "raw_streams", "packed_index_only",
                                                     "raw_index_only"}, "unknown observation evidence")
    else:
        expect(proof, sensor_evidence="historical_index")


def attach(rows, checks, manifest, strict):
    require(index(rows, key).keys() == checks.keys(), "raw and public keys differ")
    models = index(manifest or [], lambda r: key(r, model=True))
    for r in rows:
        k = key(r)
        audit = checks[k]
        for name, value in public(r).items():
            if k in HISTORY and name == "native_sha256":
                continue
            require(audit[name] == str(value), f"raw {name} mismatch {k}")
        if not flag(audit["terminal_recomputed"]):
            r.update({f: NA for f in EXTRAS})
            r["terminal_recomputed"] = "0"
            require(not strict and k in NEW and r["archive_ok"] == 0, "unrecomputed official terminal")
            continue
        recheck_outcome(k, audit, r)
        if strict and k in NEW:
            require(not audit["sensor_evidence"].endswith("_index_only"), "missing sensor payload verification")
        if k in NEW and k[:3] in models:
            model = models[k[:3]]
            for name in ("completed_sha256", "manifest_sha256"):
                if model.get(name) not in MISSING:
                    expect(model, **{name: audit[name]})
        r["native_sha256"] = audit["native_sha256"]
        if k in HISTORY and audit["decoded_frames"] != NA:
            r.update(video_decodable=1, media_evidence="independently_decoded")
        r.update({f: audit.get(f, NA) for f in EXTRAS})


def match_master(root, rows, table, *, coverage):
    """Check the same denominators, hashes and successful keys in the master's export."""
    data = {key(r): public(r) for r in rows}
    jobs = episodes(root/NF/"tables/job_ledger.csv", "policy")
    master = index(table, key)
    require(master.keys() == (ALL if coverage else data.keys()), "different master key set")
    for k, r in master.items():
        expect(r, book=jobs[k]["book"], queue=jobs[k]["queue"], method=PAPER[k[1]])
        if k not in data:
            require(r["success"] in MISSING, "master has a terminal missing from independent evidence")
            continue
        target = data[k]
        require(flag(r["success"]) == target["success"], f"official verdict mismatch {k}")
        for name in ("checkpoint_sha256", "receipt_sha256"):
            expect(r, **{name: target[name]})
        for field in ("native_sha256", "trajectory_sha256", "reset_sha256", "steps", "reason", "choice",
                      "correct_lift", "target_slot", "permutation", "stage"):
            if field in r and field in target and target[field] != NA:
                require(str(r[field]) == str(target[field]), f"master {field} disagreement {k}")


def reset_summary(rows, pairs):
    items = index((r for r in rows if r.get("terminal_recomputed") == "1"), key)
    expected = {}
    for k, r in items.items():
        ref = k[0], "NF", k[2], k[3]
        if k[1] != "NF" and ref in items:
            expected[r["source_id"]] = (r, items[ref])
    found = index(pairs, lambda r: r["control_book"])
    require(found.keys() == expected.keys(), "measured reset pair coverage")
    groups = defaultdict(list)
    for book, p in found.items():
        control, ref = expected[book]
        expect(p, task=control["task"], queue=control["queue"], method="CASR", control=control["policy"],
               train_seed=str(control["seed"]), scene_id=str(control["scene"]), casr_book=ref["source_id"],
               boundary="post_pre_move" if control["task"] == U else "post_settle")
        require(all(math.isfinite(float(p[f])) and float(p[f]) >= 0 for f in MEASURES)
                and float(p["max_object_xyz_mm"]) >= float(p["target_xyz_mm"]), "invalid reset distance")
        same = int(ref["initial_pose_sha256"] == control["initial_pose_sha256"])
        require(not same or all(float(p[f]) < 1e-8 for f in MEASURES), "identical pose has nonzero distances")
        groups[p["queue"], p["control"]].append((p, same))
    result = []
    for queue in SCENES:
        for mode in CONTROLS:
            part = groups[queue, PAPER[mode]]
            row = dict(queue=queue, method="CASR", control=PAPER[mode], pairs=len(part) or NA,
                       same_recorded_pose=sum(s for _, s in part) if part else NA)
            for f in MEASURES:
                row["peak_"+f] = max(float(p[f]) for p, _ in part) if part else NA
            result.append(row)
    return result


def failures(out, rows):
    result = []
    for q in SCENES:
        for method, name in PAPER.items():
            group = [r for r in rows if r["queue"] == q and r["method"] == method]
            counts = Counter(r.get("stage", NA) for r in group)
            stages = (("other_pad_pose_reached", "no_valid_pad_pose") if q == "U1" else
                      ("no_correct_lift", "lift_not_completed"))
            result.append(dict(queue=q, method=name, valid=len(group) or NA,
                               successes=sum(r["success"] for r in group) if group else NA,
                               missing_diagnostic=counts[NA] if group else NA,
                               **{s: counts[s] if s in stages and len(group) > counts[NA] else NA for s in
                                  ("other_pad_pose_reached", "no_valid_pad_pose", "no_correct_lift", "lift_not_completed")}))
    write(out/"sim_failures.csv", result)
