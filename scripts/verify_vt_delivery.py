"""Independent CPU release check. No model inference, data augmentation or simulation.

Re-sum the raw 16-step predictions against dit02's archived expert commands,
use the original UniVTAC local-pose evaluator on the saved physical traces,
and bind every new checkpoint to the training log, Git archive and input stats.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
from safetensors import safe_open

from report_univtac import local_pose, predicate

POLICIES = {"ACT-Tactile": "act", "DP-Tactile": "diffusion"}
FM = {"Vision": "vision", "Parallel": "parallel", "CASR": "query"}
RGB = {"ACT-RGB": "act", "DP-RGB": "diffusion"}
TASKS = ("cap", "draw", "dispense", "gauze")
UNI = "grasp_classify"


def require(test, why):
    if not test:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_bytes())


def weights(folder):
    """Read the deployed tensors, not just the numbers in manifest.json."""
    m = read(folder / "manifest.json")
    spec = m["config"]
    with safe_open(folder / "model.safetensors", framework="numpy") as f:
        for name, values in spec["stats"].items():
            layers = ("normalize_targets", "unnormalize_outputs") if name == "action" else ("normalize_inputs",)
            for layer in layers:
                for stat, array in values.items():
                    stored = f.get_tensor(layer + ".buffer_" + name.replace(".", "_") + "." + stat)
                    np.testing.assert_array_equal(np.array(array, dtype="f"), stored)
        if m["policy"] == "act":
            # Independent parameters must have updated on different data.
            l = f.get_tensor("model.backbone.left.conv1.weight")
            r = f.get_tensor("model.backbone.right.conv1.weight")
            require(not np.array_equal(l, r), "identical trained finger trunks")
        else:
            require(any(k.startswith("diffusion.rgb_encoder.") for k in f.keys()),
                    "missing native DP encoder")
        count = 0
        for k in f.keys():
            tensor = f.get_tensor(k)
            require(np.isfinite(tensor).all(), f"non-finite {k}")
            count += tensor.size
    return count


def budget(batch):
    authorized = {(task, arm, s) for arm in POLICIES.values() for task in (*TASKS, UNI)
                  for s in range(1 if task == UNI else 3)}
    for ext in (".cmd", ".rc", ".log"):
        require(len(list((batch / "logs").glob("*_train_*" + ext))) == len(authorized),
                f"unexpected training attempts {ext}")
    actual = set()
    result = []
    archives = {}
    for folder in sorted(batch.glob("*/models/*/*_s*")):
        if not folder.is_dir():
            continue
        m = read(folder / "manifest.json")
        task, arm, seed = m["task"], m["policy"], m["seed"]
        key = (task, arm, seed)
        require(key in authorized - actual and folder.name == f"{arm}_s{seed}" and
                folder.parent.name == task, f"unauthorized or duplicate training {key}")
        actual.add(key)
        stamp = read(folder / "completed.json")
        require(stamp["steps"] == m["config"]["steps"] == 8000 and m["config"]["batch"] == 128,
                f"training budget {key}")
        for name, checksum in stamp["sha256"].items():
            require(sha(folder / name) == checksum, f"changed {folder / name}")
        archive = batch / "sources" / (m["archive"] + ".tar")
        if m["archive"] not in archives:
            require(sha(archive) == m["archive"], "source archive")
            with archive.open("rb") as stream:
                revision = subprocess.check_output(["git", "get-tar-commit-id"], stdin=stream,
                                                   text=True).strip()
            with tarfile.open(archive) as tar:
                code = {entry.name: hashlib.sha256(tar.extractfile(entry).read()).hexdigest()
                        for entry in tar if entry.name.endswith(".py") and entry.isfile()}
            archives[m["archive"]] = (revision, code)
        revision, code = archives[m["archive"]]
        require(m["git"] == revision and all(code["scripts/vt_baselines/"+k] == v
                for k, v in m["shared"].items()) and all(code["scripts/"+k] == v
                for k, v in m["source"].items()), "unbound training source")
        logs = list((batch / "logs").glob(f"{task}_{arm}_s{seed}_train_*.rc"))
        require(len(logs) == 1 and logs[0].read_text().strip() == "0", f"job rc {key}")
        command = logs[0].with_suffix(".cmd").read_text().split()
        require(command[-4:] == [task, arm, str(seed), "train"] and command[-6] == m["archive"]
                and command[-7] == revision, "wrong launch command")
        pre = logs[0].with_name(logs[0].name.replace("_train_", "_check_"))
        require(pre.read_text().strip() == "0" and
                pre.with_suffix(".cmd").read_text().split() == command[:-1] + ["check"]
                and f"PREFLIGHT {task} {arm} {seed}" in pre.with_suffix(".log").read_text(),
                f"wrong pre-training check {key}")
        original = folder.parents[2] / "preflight" / task / revision / (folder.name + ".json")
        require(sha(original) == sha(folder / "preflight.json"), f"preflight changed {key}")
        stdout = logs[0].with_suffix(".log").read_text()
        require("COMPLETE " in stdout and m["uuid"] in stdout, "missing job exit evidence")
        loss = np.load(folder / "losses.npy", allow_pickle=False)
        progress = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
        require(loss.shape == (8000,) and np.isfinite(loss).all() and progress[-1]["step"] == 8000 and
                all(loss[row["step"]-1] == row["loss"] for row in progress), "training log mismatch")
        result.append(dict(task=task, arm=arm, seed=seed, updates=len(loss), uuid=m["uuid"],
                           hardware=m["device"], git=revision, archive=m["archive"],
                           state_elements=weights(folder), params=m["params"],
                           checkpoint=stamp["sha256"]["model.safetensors"],
                           order=m["order_sha256"], init=m["initialization_sha256"],
                           peak_mib=progress[-1]["peak_mib"], training_s=stamp["train_seconds"],
                           command=logs[0].with_suffix(".cmd").name, log_sha256=sha(logs[0].with_suffix(".log"))))
    require(actual == authorized and sum(r["updates"] for r in result) == 208000, "missing training runs")
    return result


def fr3(batch, paper):
    table = records(paper / "table1.csv")
    expected = {(panel, method, slot)
                for panel, methods, slot in (("H200", POLICIES, "Native"), ("RTX 5090", FM, "Full"),
                                             ("H20", FM, "Full"), ("H20", ["Parallel", "CASR"], "Avg"))
                for method in methods}
    require(len(table) == len(expected) and
            {(r["device"], r["method"], r["slots"]) for r in table} == expected, "FR3 panels")
    history = batch.parent / "fr3_subtasks_20261217" / "models"
    for task in TASKS:
        with np.load(history / "dit02" / task / "validation.npz") as ref:
            ids, y = ref["ids"], ref["target"].astype("d")
        for r in table:
            name = r["method"]
            if name in POLICIES:
                mode = POLICIES[name]
                path = batch / "fr3/models" / task
            else:
                mode = FM[name]
                if r["device"] == "RTX 5090":
                    path = history / "dit02" / task
                else:
                    cohort = "space01" if mode == "vision" else "time01"
                    path = history / cohort / task / ("time_mean" if r["slots"] == "Avg" else "full")
            sse, n = 0., 0
            for seed in range(3):
                with np.load(path / f"{mode}_s{seed}/val.npz", allow_pickle=False) as val:
                    np.testing.assert_array_equal(ids, val["ids"])
                    if name in POLICIES:
                        np.testing.assert_array_equal(y, val["target"])
                    predictions = val["native"]
                    require(predictions.shape == (1 if mode == "act" else 4, len(y), 16, 8), name)
                    for draw in predictions:
                        e = draw[..., :7] - y[..., :7]
                        sse += np.vdot(e, e)
                        n += e.size
            np.testing.assert_allclose(float(r[task+"_mrad"]), np.sqrt(sse/n)*1000, atol=1e-9, rtol=0)
    return len(table)*4


def trial(folder, start):
    meta = read(folder / "result.json")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        hit = {k: predicate(*local_pose(z["item"], z[k][0])) for k in ("orange", "green")}
        goal = "orange" if meta["choice"] == "rough" else "green"
        require(goal == meta["goal"], "wrong official target mapping")
        np.testing.assert_array_equal(hit[goal], z["success"])
        require(bool(hit[goal][-1]) == meta["success"] and not hit[goal][:-1].any(), "termination")
        when = np.flatnonzero(hit["orange"] | hit["green"])
        correct = bool(len(when) and hit[goal][when[0]])
        p, u, q = (z[k].astype("d") for k in ("predicted", "target", "q"))
        np.testing.assert_array_equal(u, p[:, start:start+8].reshape(-1, 8)[:len(u)])
        np.testing.assert_array_equal(np.diff(z["physical"]), np.full(len(u), 2))
        # Compare the original order (1 vs 9 for DP) at every eight-command boundary.
        drift = [np.linalg.norm(a[start+8, :7]-b[start, :7], ord=np.inf)*1000
                 for a, b in zip(p[:-1], p[1:])]
        err = np.linalg.norm(u[:, :7]-q[1:, :7], ord=1, axis=1)*(1000/7)
        jump = np.linalg.norm(np.diff(u[:, :7], axis=0), ord=np.inf, axis=1)*1000
        continuous = (len(u) >= 16 and drift[0] <= 20 and jump[7] <= 25 and err[8:16].mean() <= 1
                      and err.mean() <= 1.1 and max(drift) <= 50 and max(jump) <= 50 and max(err) <= 5)
        choice = "orange" if u[7, 6]-q[0, 6] < -.001 else "green" if u[7, 6]-q[0, 6] > .001 else "undetermined"
    return meta["choice"], int(meta["success"]), int(correct), int(continuous), err.mean(), choice


def uni(batch, paper):
    rows = records(paper / "table2.csv")
    require(len(rows) == 7 and {r["method"] for r in rows} == set(POLICIES) | set(RGB) | set(FM),
            "UniVTAC policies")
    indexed = {(r["method"], int(r["scene"])): r for r in records(paper / "uni_scenes.csv")}
    require(len(indexed) == 35, "unpaired scenes")
    root = batch.parent
    for r in rows:
        name = r["method"]
        if name in POLICIES:
            prefix, label = batch / "uni/sim", POLICIES[name]+"_tactile"
        elif name in RGB:
            prefix, label = root / "univtac_20261223/output/rgb01", RGB[name]
        elif name == "Vision":
            prefix, label = root / "uni_20261225_083247/b/s3/sim", FM[name]
        else:
            prefix, label = root / "uni_20261225_095514/eval" / FM[name] / "01/sim", FM[name]
        results = []
        for scene in range(8800, 8805):
            obs = trial(prefix / f"{scene}_{label}", int(label.startswith("diffusion")))
            details = indexed[name, scene]
            require(obs[5] == details["plan_direction"] and
                    tuple(map(int, [details["success"], details["first_correct"], details["strict_all"]]))
                    == obs[1:4], f"scene mismatch {name} {scene}")
            results.append(obs)
        rough, plain = ([v for v in results if v[0] == key] for key in ("rough", "plain"))
        require((len(rough), len(plain)) == (3, 2), "class counts")
        summary = [5, sum(x[1] for x in results), sum(x[1] for x in rough), sum(x[1] for x in plain),
                   50*(np.mean([x[2] for x in rough])+np.mean([x[2] for x in plain])),
                   sum(x[3] for x in results), np.median([x[4] for x in results])]
        fields = ["total", "success", "rough", "plain", "balanced_first_pct", "continuous", "median_mae_mrad"]
        np.testing.assert_allclose(summary, [float(r[k]) for k in fields], rtol=0, atol=1e-9)
    return len(rows)*5


def deployment(batch):
    """Bind physical rollouts to the deployed Git archive and successful peer exits."""
    root = batch / "uni"
    sim = root / "sim"
    plans = list((sim / "sessions").glob("*/plan.json"))
    require(len(plans) == 1, "expected one rollout session")
    plan = read(plans[0])
    claims = {p.parent.name: read(p) for p in sim.glob("*/claimed.json")}
    require(len(plan["cases"]) == len(claims) == 10 and set(plan["cases"]) == set(claims)
            and all(v["session"] == plans[0].parent.name and v["no_retry"] for v in claims.values()),
            "missing, repeated or foreign reset")
    require(plan["train_seed"] == 0 and plan["seeds"] == list(range(8800, 8805))
            and [plan[k] for k in ("horizon", "prefix", "clock", "decimation", "step_lim")]
            == [16, 8, 60, 2, 300] and plan["score"] == "official task.eval_success", "execution protocol")
    require(plan["preflight"] == [[0.] * 3] * 2, "nonzero offline / online difference")
    src = batch / "sources" / (plan["archive"] + ".tar")
    require(sha(src) == plan["archive"], "changed rollout source package")
    with src.open("rb") as f:
        git = subprocess.check_output(["git", "get-tar-commit-id"], stdin=f, text=True).strip()
    with tarfile.open(src) as tar:
        for k, expected in plan["implementation"].items():
            require(hashlib.sha256(tar.extractfile("scripts/"+k+".py").read()).hexdigest() == expected,
                    f"changed implementation {k}")
    peers = {}
    for role in ("check", "model", "sim"):
        folders = list((root / "logs").glob(role + ".*"))
        require(len(folders) == 1, f"expected one {role} process")
        d = folders[0]
        require(all((d / rc).read_text().strip() == "0" for rc in ("python.rc", "exit_code"))
                and plan["archive"] in (d / "command.txt").read_text(), f"peer {role}")
        peers[role] = dict(command=sha(d / "command.txt"), log=sha(d / (role + ".log")),
                           uuid=(d / "gpu").read_text().split(",")[1].strip(), exit_code=0)
    return dict(session=plans[0].parent.name, plan_sha256=sha(plans[0]), git=git, archive=plan["archive"],
                simulator=plan["simulator"], upstream=plan["upstream"], config=plan["config"],
                preflight=plan["preflight"], peers=peers, ledger_sha256=sha(sim / "complete.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--paper", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cases = list((a.batch / "uni/sim").glob("*/claimed.json"))
    require(len(cases) == 10, "wrong number of official resets")
    audit = read(a.paper / "audit.json")
    for filename, value in audit["sha256"].items():
        require(sha(a.paper / filename) == value, f"paper checksum mismatch {filename}")
    report = dict(rollouts=len(cases), deployment=deployment(a.batch), fr3_cells=fr3(a.batch, a.paper),
                  uni_episodes=uni(a.batch, a.paper), fits=budget(a.batch),
                  table1=sha(a.paper / "table1.csv"), table2=sha(a.paper / "table2.csv"))
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("Verified", report["fr3_cells"], "FR3 cells,", report["uni_episodes"],
          "UniVTAC scenes,", len(report["fits"]), "new fits")


if __name__ == "__main__":
    main()
