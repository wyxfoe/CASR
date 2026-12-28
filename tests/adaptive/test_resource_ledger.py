"""No credentials, remote host or GPU is needed for resource accounting tests."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return tuple(importlib.import_module(f"adaptive_{m}") for m in (
        "accounting", "close_workspace", "profile_cohort", "plan"))


def history():
    jobs = {
        k:dict(host="h200", revision="a", package="b", device=dev)
        for k,dev in (("tr_draw_D_s0_01", "testgpu"), ("profile_01", "testgpu"), ("td02", "cpu"))}
    def record(dev, lo, hi):
        return dict(started=f"2026-01-01T01:{lo}:00+00:00", finished=f"2026-01-01T01:{hi}:00+00:00",
                    identity=f"a b {dev}", exitcode="0", now=0, heartbeat=1,
                    **{"usage.csv":"irrelevant, 25, 2000, 100\nalso, 55, 3000, [N/A]"})
    return jobs, {k:record(v["device"], *t) for (k,v),t in
                  zip(jobs.items(), (("10","25"), ("25","40"), ("10","40")))}


def test_exclusive_elapsed_time_and_anonymization(modules):
    resources = modules[0]
    jobs, records = history()
    rows, summary = resources.audit(jobs, records, terminal=True)
    assert summary["by_role"] == {"training": .25, "steady_timing": .25}
    assert summary["devices"] == 1 and summary["reserved_gpu_hours"] == .5
    assert all((r["peak_mib"], r["mean_power_w"], r["mean_util_percent"]) == (3000,100,40) for r in rows)
    assert not any("testgpu" in json.dumps(r) for r in rows)


def test_trust_only_complete_matching_nonoverlapping_leases(modules):
    resources = modules[0]
    jobs, records = history()
    p = records["profile_01"]
    p["exitcode"] = ""
    with pytest.raises(ValueError, match="unclosed"):
        resources.audit(jobs, records, terminal=True)
    p["exitcode"] = "7"
    assert resources.audit(jobs, records, terminal=True)[1]["failed"] == ["profile_01"]
    p["started"] = "2026-01-01T01:24:59+00:00"
    with pytest.raises(ValueError, match="overlap"):
        resources.audit(jobs, records)
    p["identity"] = "unrelated job"
    with pytest.raises(ValueError, match="revision"):
        resources.audit(jobs, records)


def test_isolated_profile_budget_and_native_modes(modules):
    _, _, perf, plan = modules
    assert perf.GROUPS[plan.TM] == ("V", "D", "IS", "Full", "DPX")
    assert perf.GROUPS[plan.UNI] == plan.TASKS[plan.UNI]
    for task, modes in perf.GROUPS.items():
        for mode in modes:
            cmd = perf.command(task, mode)
            assert '--seed 0 --warmup 20 --repeats 100' in cmd
            assert 'adaptive_timing.py' in cmd and f"{task}/{mode}_s0" in cmd
    with pytest.raises(ValueError):
        perf.command(plan.UNI, "DPX")


@pytest.mark.skipif(not shutil.which("rsync"), reason="requires rsync CLI")
def test_transient_evidence_does_not_overwrite_a_durable_file(modules, tmp_path):
    _, close, _, plan = modules
    work, real = tmp_path/"work", tmp_path/"real"
    for root in (work, real):
        for d in ("logs", "leases", "requests"):
            (root/"control"/d).mkdir(parents=True)
        tr = root/"train"/"draw"/"Full_s0"
        tr.mkdir(parents=True)
        (tr/"model.pt").write_bytes(b"dummy")
        plan.emit(tr/"completed.json",plan.encoded(dict(sha256={"model.pt":plan.sha(tr/"model.pt")})))
    c = work/"control"
    for f in ("train_plan.csv", "rollout_plan.csv"):
        (c/f).write_text("example\n")
    d = c/"leases"/"job"
    d.mkdir()
    (d/"identity").write_text("a b c")
    (d/"finished").write_text("time")
    (d/"exitcode").write_text("0")
    (c/"requests"/"job").mkdir()
    (c/"requests"/"job"/"launcher").write_text("1")
    (c/"logs"/"job.log").write_text("verified")
    (c/"leases"/"unrelated").symlink_to(real/"control"/"leases")
    (c/"unreferenced").write_text("local")
    inventory = dict(jobs={"job":"a b c"}, proofs={},
                     results={"train/draw/Full_s0":plan.sha(tr/"completed.json")})
    code = f"inventory = {inventory!r}\n" + close.FINALIZE
    def run():
        return subprocess.run([sys.executable,"-",str(work),str(real)], input=code,
                              capture_output=True, text=True)
    r = run()
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["leases"] == 1
    assert not (real/"control"/"unreferenced").exists()
    dst = real/"control"/"logs"/"job.log"
    assert dst.read_text() == "verified"
    assert run().returncode == 0
    dst.write_text("archived")
    conflict = run()
    assert conflict.returncode and "conflicting original" in conflict.stderr
    assert dst.read_text() == "archived"
    (real/"train"/"draw"/"Full_s0"/"model.pt").write_bytes(b"incorrect")
    assert "file changed" in run().stderr
