"""Static release verification, preflight publication and per-model deployment gate.

There is no dispatcher loop here. These commands have no optimizer, sampling
or environment entry point and consume no tickets.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from subprocess import check_output
import sys

from recog07_freeze_common import MODES, PROJECT, SCENES, TASK, WINDOWS, require
from recog07_freeze_dispatch import (BASE, atomic, key, now, read, result_dir,
                                     sha, valid_hash, verify_fixed)


def install(run):
    from importlib import import_module
    import torch
    import recog07_freeze_train as fit
    from recog07_freeze_train_cache import load_sample
    from recog07_freeze_worker import source_hashes
    from tacmind_features import jepa_sha
    from openvitac_fm import ROOT
    git = os.environ["CASR_GIT_REVISION"]
    require(valid_hash(git, 40) and ROOT == run/"src"/git
            and Path(sys.executable) == run.parent/"worker/bin/python" and not torch.cuda.is_available(),
            "use the CPU-only deployed worker for installation checks")
    local = {}
    for name in ("recog07_freeze_common", "recog07_freeze_train", "recog07_freeze_train_run",
                 "recog07_freeze_train_cache", "recog07_freeze_worker", "recog07_freeze_dispatch",
                 "recog07_freeze_rollout_archive", "openvitac_fm", "tacmind_rollout",
                 "tacmind_features", "train_tacmind", "train_casr_crossed"):
        p = Path(import_module(name).__file__).resolve()
        require(p == ROOT/"scripts"/(name+".py"), "external import "+name)
        local[name] = sha(p)
    c = run / "control"
    versions = read(c/"versions.json")
    for p, h in versions["files"].items():
        require(sha(run.parent/p) == h, "metadata drift "+p)
    require(sha(ROOT/"runs/tactile_ae_v3.pt") == versions["ae"]
            and jepa_sha() == versions["jepa"] and versions["worker"]["torch"] == str(torch.__version__),
            "encoder or runtime drift")
    features = run/"train/features"
    windows = {}
    for w in WINDOWS:
        windows[w] = fit.feature_identity(features,w)
        sample = load_sample(features,w,1201007,52)
        require(sample["q"].shape == (9,) and sample["y"].shape == (16,8), "bad cached axes")
    return dict(passed=True, checked=now(), git=git, python=sys.executable, source_root=str(ROOT),
                imports=local, sources=fit.source_hashes(), worker=source_hashes(),
                fixed=verify_fixed(c), package=sha(ROOT/"source.sha256"), windows=windows)


def verify_preflight(run, revision, test_log):
    from recog07_freeze_train import INIT_SHA, FEATURE_SHA, source_hashes
    code = Path(__file__).resolve().parents[1]
    c = run/"control"
    require(not list((c/"claims").glob("*.json")), "preflight must precede training")
    fixed = verify_fixed(c)
    require(check_output(["git","rev-parse","HEAD"],cwd=code,text=True).strip() == revision
            and not check_output(["git","status","--porcelain"],cwd=code,text=True), "unsealed source tree")
    checks = {}
    files = {"join":"joined.json", "sensor":"worker01/completed.json",
             "simulator":"remote_static/completed.json", "l20":"l20_install.json",
             "h200":"h200_install.json"}
    for k, rel in files.items():
        item = read(c/rel)
        require(item["passed"] is True, "failed check "+k)
        checks[k] = item
    join, worker, static, sim, train = checks.values()
    require(train["sources"] == sim["sources"] == source_hashes()
            and train["worker"] == sim["worker"] == worker["source_sha256"]
            and train["fixed"] == sim["fixed"] == join["fixed"] == fixed
            and train["git"] == sim["git"] == revision
            and train["package"] == sim["package"]
            and train["imports"] == sim["imports"] and train["windows"] == sim["windows"],
            "deployment does not match training")
    relevant = ["scripts/recog07_freeze_rollout_io.py","scripts/recog07_freeze_rollout_static.py",
                "scripts/recog07_freeze_common.py","scripts/tacmind_rollout.py","scripts/eval_tacmind.py"]
    for ref, paths in [(static["git"],relevant), (join["git"],["scripts/recog07_freeze_common_check.py"])]:
        require(not check_output(["git","diff","--name-only",ref,revision,"--",*paths],cwd=code),
                "static check code changed")
    require(static["alignment"]["matching_control_and_camera_episodes"] == 80
            and static["schedule"]["seeds"] == list(SCENES) and static["schedule"]["max_steps"] == 552
            and static["free_bytes"] >= static["max_rgb_bytes"] and static["io"]["exact"]
            and static["io"]["write_bytes_s"] >= static["io"]["realtime_bytes_s"]
            and static["resets"] == worker["resets"] == join["resets"] == join["updates"] == 0,
            "simulator check incomplete")
    audit = read(run/"train/data_audit.json")
    require(join["cache_sha256"] == FEATURE_SHA == sha(run/"train/features/complete.json")
            and join["worker_sha256"] == sha(c/files["sensor"])
            and join["audit_sha256"] == sha(run/"train/data_audit.json")
            and audit["windows"] == [20933,2318] and not audit["test_payloads"]
            and len(audit["episodes"]) == 90 and len(join["samples"]) == 6
            and [p["mode"] for p in join["paths"]] == list(MODES)
            and all(p["block1_exact"] and p["output_projection_untouched"] and p["init_sha256"] == INIT_SHA
                    and p["tokens"] == [6,64,512] for p in join["paths"]), "unsupported preflight")
    for w, h in worker["sha256"].items():
        require(h == sha(c/"worker01"/w), "worker bytes changed")
    for p in ("protocol.json", "versions.json", "metrics.json"):
        require(read(c/p)["project"] == PROJECT, "wrong campaign")
    require(read(c/"protocol.json")["metrics_sha256"] == fixed["metrics.json"]
            and read(c/"protocol.json")["base"] == BASE, "wrong preregistration")
    require(test_log.with_suffix(".rc").read_text().strip() == "0" and " passed" in test_log.read_text(),
            "missing successful CPU tests")
    return dict(project=PROJECT, git=revision, passed=True, time=now(), fixed=fixed,
                checks={p:sha(c/p) for p in files.values()}, tests=sha(test_log),
                package=train["package"], modes=join["paths"], updates=0, resets=0,
                windows=audit["windows"], train_episodes=80, val_episodes=10,
                cache_sha256=FEATURE_SHA, train_seed=0, validation="native only")


def deployment(run, window, mode, report):
    k = key(window,mode)
    f = result_dir(run,window,mode)
    trained = read(f/"completed.json")
    c = run/"control"
    data = read(report)
    joins = read(c/"joined.json")
    reference = [s for s in joins["samples"] if s["window"] == window]
    require(data["passed"] is True and data["task"] == TASK and data["episode"] == 1201007
            and data["ticks"] == [0,4,52] and data["resets"] == 0
            and [x["t"] for x in data["rows"]] == data["ticks"]
            and (data["window"],data["mode"],data["train_seed"]) == (window,mode,0)
            and data["git"] == trained["git"] == read(c/"preflight.json")["git"]
            and data["source_sha256"] == read(c/"l20_install.json")["worker"]
            and data["policy_sha256"] == trained["policy_sha256"] == sha(f/"policy.pt")
            and data["validation_sha256"] == sha(f/"val.npz")
            and data["train_receipt_sha256"] == sha(f/"completed.json")
            and data["train_receipt_sha256"] == read(c/"receipts"/(k+".json"))["receipt_sha256"],
            "wrong deployment model")
    for i,r in enumerate(data["rows"]):
        require(r["input_sha256"] == reference[i]["input_sha256"]
                and r["condition_sha256"] == joins["normalized_state_sha256"][i]
                and r["exact"] is True and r["singleton"]["arm_rad"] == r["singleton"]["gripper"] == 0
                and r["validation"]["passed"] and r["validation"]["arm_rad"] <= .005
                and r["validation"]["gripper"] <= .05 and r["visual"]["rel_l2"] <= .05
                and r["touch"]["rel_l2"] <= .005, "failed worker equivalence")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op",choices=("install","preflight","deployment"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--revision")
    parser.add_argument("--test-log",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--window",choices=WINDOWS)
    parser.add_argument("--mode",choices=MODES)
    a = parser.parse_args()
    run = a.run.resolve()
    require(run.name == PROJECT, "wrong campaign")
    if a.op == "install":
        value, out = install(run), run/"control/install.json"
    elif a.op == "preflight":
        value = verify_preflight(run,a.revision,a.test_log)
        out = run/"control/preflight.json"
    else:
        value = deployment(run,a.window,a.mode,a.report)
        out = run/"control/deployment"/(key(a.window,a.mode)+".json")
    atomic(out,value)
    print(out.name,sha(out))


if __name__ == "__main__":
    main()
