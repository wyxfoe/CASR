"""Smoke-test swap orchestration without a network, GPU, images, or checkpoints."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("both", [False, True])
def test_read_mode_runner_refuses_overwrites_and_propagates_failure(tmp_path, both):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = Path(__file__).resolve().parents[1] / "scripts" / "run_read_mode_swap.sh"
    runner = scripts / source.name
    shutil.copyfile(source, runner)
    runs = tmp_path / "runs"
    for arm in "ABCD":
        run = runs / f"mech_{arm}"
        run.mkdir(parents=True)
        (run / "policy.pt").write_text("untouched")
        (run / "eval_val.json").write_text("{}")
    # The fake evaluator checks exact arguments and produces every expected path.
    stub = """
import os, sys
from pathlib import Path

def arg(name):
    return sys.argv[sys.argv.index(name) + 1]

arm = Path(arg("--ckpt")).parent.name[-1]
assert arg("--split") == "val" and arg("--seed") == "0" and arg("--windows") == "128"
assert arg("--cache") == "cache/ep*.npz"
assert os.environ["CUDA_VISIBLE_DEVICES"] == str("ABCD".index(arm) % 2)
if os.environ.get("FAIL") == arm:
    raise SystemExit(7)
if "--both-modes" in sys.argv:
    out = Path(arg("--out"))
    out.mkdir()
    for key in ("fixed.json","fixed.npz","refresh.json","refresh.npz"):
        (out/key).write_text(arm)
else:
    mode = "refresh" if arm in "AC" else "fixed"
    assert arg("--read-mode") == mode
    target = Path(arg("--json"))
    assert target.name == "eval_" + mode + ".json"
    target.write_text(arm)
"""
    (scripts / ("eval_sampling.py" if both else "audit_metrics.py")).write_text(stub)
    cmd = ["bash", str(runner)] + (["--sample-both"] if both else [])
    env = dict(os.environ, PY=sys.executable, RUNS=str(runs), OUT=str(tmp_path / "results"),
               CODE=str(tmp_path), CACHE="cache/ep*.npz", FAIL="")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert ("SAMPLING_DONE" if both else "SWAP_DONE") in result.stdout
    repeat = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert repeat.returncode != 0 and "overwrite" in repeat.stderr
    for arm in "ABCD":
        assert (runs / f"mech_{arm}" / "policy.pt").read_text() == "untouched"

    new_runs = tmp_path / "rerun"
    shutil.copytree(runs, new_runs, ignore=shutil.ignore_patterns("eval_fixed.json", "eval_refresh.json"))
    env.update(RUNS=str(new_runs), OUT=str(tmp_path / "failed"), FAIL="B")
    failed = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert failed.returncode != 0 and "B failed" in failed.stderr
    assert "DONE" not in failed.stdout
    assert not list((tmp_path / "failed").glob("C.*.log"))
