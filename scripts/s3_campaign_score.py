"""Second, CPU-only scorer. Read controller and trajectory files directly, without policy inference."""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import numpy as np

from campaign_shared import SCENES, digest
from campaign_shared_plan import read, sha
from s3_campaign_contract import (LABELS, MODES, OLD_RUN, PAD, VISION, read_job, require,
                                  vision_job)

ENV_SHA = "8fa90936310ff445a72eb716a53d68d88a4f6d272c4d684110f468cefcfcf500"
INPUT_SHA = "a3077f99d805ebf075b8d5e21ff9a6b10e4492573460998eb437273ded32a6cc"


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def signed(pose, pad):
    # Native poses are wxyz. Inverse rotation via conjugate quaternion vector product.
    def unit(q):
        n = np.linalg.norm(q, axis=-1, keepdims=True)
        require(np.max(abs(n - 1)) < 1e-4, "non-unit pose")
        return q / n

    def rotate(q, v):
        xyz = q[..., 1:]
        inner = np.cross(xyz, v)
        return v + 2 * (q[..., :1] * inner + np.cross(xyz, inner))

    a = np.asarray(pose, float)
    p = np.asarray(pad, float)
    q = unit(p[3:])
    delta = rotate(q * [1, -1, -1, -1], a[:, :3] - p[:3]) - [0, 0, .015]
    up = np.array([0., 0., 1.])
    cosine = rotate(unit(a[:, 3:]), up) @ rotate(q, up)
    return delta, cosine


def pose_hits(pose, pad):
    d, c = signed(pose, pad)
    return ((np.abs(d) < [.020, .020, .010]).all(axis=1) & (c > .965))


def score(z, goal):
    """Strict second gate uses same-time predictions, not predicted versus pre-state."""
    target, measured = z["target"].astype(float), z["q"].astype(float)
    pred = z["predicted"].astype(float)
    n = len(target)
    require(16 <= n <= 300 and target.shape == (n, 8) and measured.shape == (n+1, 9) and
            pred.shape == ((n+7)//8, 16, 8), "invalid trajectory width or duration")
    np.testing.assert_array_equal(target, pred[:, :8].reshape(-1, 8)[:n])
    np.testing.assert_array_equal(np.diff(z["physical"]), np.full(n, 2))
    np.testing.assert_allclose(z["time"], np.arange(n+1)/60, rtol=0, atol=5e-7)
    e = np.abs(target[:, :7]-measured[1:, :7]).mean(axis=1)*1000
    jumps = np.abs(np.diff(target[:, :7], axis=0)).max(axis=1)*1000
    rewrites = np.abs(pred[1:, 0, :7]-pred[:-1, 8, :7]).max(axis=1)*1000
    early = rewrites[0] <= 20 and jumps[7] <= 25 and e[8:16].mean() <= 1
    clean = early and e.mean() <= 1.1 and e.max() <= 5 and jumps.max() <= 50 and rewrites.max() <= 50
    item = z["item"].astype(float)
    pads = {p: z[p][0].astype(float) for p in ("orange", "green")}
    ok = {p: pose_hits(item, pad) for p, pad in pads.items()}
    np.testing.assert_array_equal(ok[goal], z["success"])
    win = first(ok[goal])
    require(win == n or (win is None and n == 300), "unexpected stop time")
    other = "green" if goal == "orange" else "orange"
    other_t = first(ok[other])
    require(not np.any(ok[goal] & ok[other]), "ambiguous pad assignment")
    pad = other if other_t is not None else (goal if win is not None else "none")
    axis = (pads[goal]-pads[other])[:2]
    proj = (item[:, :2]-item[0, :2]) @ axis / np.linalg.norm(axis) * 1000
    return dict(steps=n, success=int(win is not None), first_pad=pad,
                first_correct=int(pad == goal), first_goal=win, first_other=other_t,
                strict_second=int(early), strict_all=int(clean), joint=int(clean and win is not None),
                rewrite8=rewrites[0], jump8=jumps[7], block2_mae=e[8:16].mean(),
                first16_mae=e[:16].mean(), all_mae=e.mean(), axis8=proj[8], axis16=proj[16],
                delta2=proj[16]-proj[8], max_rewrite=rewrites.max(),
                max_rewrite_t=8*(1+int(rewrites.argmax())), max_jump=jumps.max(),
                max_jump_t=int(jumps.argmax())+1, max_step_mae=e.max(),
                max_step_mae_t=int(e.argmax())), proj


def scene_input(folder, job, sc, item, z):
    """Verify each committed request, including its actual path through the transformer."""
    h = job["checkpoint_sha256"]
    tag = f'{job["job_id"]}_{sc}_{job["mode"]}'
    index = folder / (tag+".json")
    require(sha(index) == item["episodes"][f'{sc}_{job["mode"]}'], "changed episode index")
    ev = read(index)
    require(ev["job"] == job and ev["scene"] == sc, "incorrect input scene")
    times = []
    for t in range(0, len(z["target"]), 8):
        p = folder / f"{tag}_{t:03d}.npz"
        row = ev["receipts"][p.name]
        require(row == item["receipts"][p.name] and row["weights"] == h and
                sha(p) == row["sha256"], "receipt, checkpoint or input mismatch")
        with np.load(p, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["key"], [MODES.index(job["mode"]), sc, t])
            require(a["job"].tobytes().hex() == digest(job), "wrong input key")
            np.testing.assert_array_equal(a["physical"], z["predicted"][t//8])
            np.testing.assert_array_equal(a["prefix"], a["physical"][:8])
            np.testing.assert_array_equal(a["state"][-1], z["q"][t, :8])
            np.testing.assert_array_equal(a["condition"][:, :8], a["effective"])
            np.testing.assert_array_equal(a["x"], a["x_native"])
            np.testing.assert_allclose(a["effective"][0], z["q"][t, :8]/([1.]*7+[.04]),
                                       rtol=2e-6, atol=2e-7)
            for key, mode in (("query_delta_l2", "query"), ("direct_l2", "parallel")):
                v = a[key]
                require(v.shape == (20,) and np.isfinite(v).all() and
                        ((v > 0).all() if job["mode"] == mode else (v == 0).all()), "route mismatch")
            times.append(float(a["compute_ms"].item()))
    require(len(times) == len(ev["receipts"]), "extra requests")
    return times


def audit(evidence, run, mode):
    folder = (evidence / "runs" / OLD_RUN / "b/s3" if mode == "vision"
              else run / "eval" / mode / "01")
    job = (vision_job() if mode == "vision" else read_job(folder / "job.json"))
    require(job["mode"] == mode and job == read(folder / "job.json"), "unexpected job")
    manifest = folder / "inputs/inputs.json"
    if mode == "vision":
        require(sha(manifest) == INPUT_SHA and sha(folder / "train/policy.pt") == VISION,
                "bad Vision reference")
    item = read(manifest)
    require(item["job"] == job and item["fusion"] == mode and item["cond_dim"] == 8
            and item["weights"]["policy.pt"] == job["checkpoint_sha256"], "deployment mismatch")
    rows, axes, latency = [], [], []
    for sc in SCENES:
        c = folder / "sim" / f"{sc}_{mode}"
        r = read(c / "result.json")
        choice = str(np.random.default_rng(sc).choice(["rough", "plain"]))
        require(r["choice"] == choice == LABELS[sc] and r["goal"] == PAD[choice] and
                r["scene"] == sc and r["policy"] == mode and r["train_seed"] == 0 and
                r["checkpoint"] == job["checkpoint_sha256"] and r["clock_hz"] == 60 and
                r["contact_initialization"] == "official pre_move", "scene labels or clock")
        for name in ("trajectory.npz", "rgb.zip"):
            require(sha(c/name) == r["files"][name], "damaged scene file")
        ctrl = read(c/"controller.json")
        require(ctrl["result"] == sha(c/"result.json") and ctrl["file"] == sha(c/"controller.npz")
                and ctrl["job"] == job, "controller checksum")
        with np.load(c/"trajectory.npz") as z, np.load(c/"controller.npz") as controller:
            for k in ("receiver", "sim_buffer", "adopted"):
                np.testing.assert_array_equal(controller[k][1:], z["target"][:, [0,1,2,3,4,5,6,7,7]])
            score1, proj = score(z, r["goal"])
            require(score1["success"] == int(r["success"]) and score1["steps"] == r["steps"],
                    "official outcome or step count mismatch")
            ms = scene_input(folder/"inputs", job, sc, item, z)
            require(len(ms) == len(z["worker_ms"]), "wrong request count")
            latency.extend(dict(mode=mode, scene=sc, t=i*8, compute_ms=m,
                                worker_ms=z["worker_ms"][i]) for i, m in enumerate(ms))
            rows.append(dict(mode=mode, scene=sc, choice=choice, goal=r["goal"], **score1,
                             requests=len(ms), trace_sha256=r["files"]["trajectory.npz"],
                             weights_sha256=job["checkpoint_sha256"], result_sha256=ctrl["result"]))
            axes.extend(dict(mode=mode, scene=sc, t=t, proj_mm=y) for t, y in enumerate(proj))
    require(len(latency) == len(item["receipts"]) and len(item["episodes"]) == 5,
            "extra or missing inputs")
    if mode == "vision":
        require([r["success"] for r in rows] == [0,0,1,0,1] and
                all(r["first_pad"] == "green" and r["strict_all"] for r in rows) and
                abs(np.median([r["all_mae"] for r in rows]) - .229) < .001, "baseline discrepancy")
    return rows, axes, latency


def table(path, rows):
    with Path(path).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=(*MODES, "all"), default="all")
    a = p.parse_args()
    require(sha(a.evidence / "runs/univtac_20261223/UniVTAC/envs/grasp_classify.py") ==
            ENV_SHA, "official task changed")
    scores, axes, latency = [], [], []
    for mode in MODES if a.mode == "all" else [a.mode]:
        rows, series, times = audit(a.evidence, a.run, mode)
        print(mode, "completed", sum(row["success"] for row in rows), "first",
              [r["first_pad"] for r in rows], "strict", sum(row["strict_all"] for row in rows),
              "median", np.median([r["all_mae"] for r in rows]), "requests", len(times))
        scores.extend(rows)
        axes.extend(series)
        latency.extend(times)
    a.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("scores", scores), ("projection", axes), ("latency", latency)):
        table(a.out/(name+".csv"), data)


if __name__ == "__main__":
    main()
