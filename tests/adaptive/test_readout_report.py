"""Generate tiny local probe archives on CPU, never train or access external data."""
import csv
from copy import deepcopy
import json

import numpy as np
import pytest
import torch
from torch import nn

from adaptive_probe import capture_initial, probe
import adaptive_probe_report as report
from tacloop.adaptive_readout import AdaptiveReadout, MODES


def _velocity(read, features, observer=None):
    read.observer = observer
    current = features["current"][:, :, :512].float()
    m0 = current.unflatten(1, (2, 2, 16)).mean(2).flatten(1, 2)
    hist = features.get("past", current)[:, :, :512].float()
    touch = (features.get("touch"), features.get("instant"))
    mem = m0, hist, features["length"] > 0

    def flow(x, tau, global_cond):
        h = x.repeat(1, 1, 64) + tau[:, None, None] + global_cond[:, None].repeat(1, 16, 64)
        return (h + read(h, touch, mem))[:, :, :8]
    return flow


def _grid(mode, step=8000):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(342)
        features = dict(current=torch.randn(8, 64, 1024).half(), past=torch.randn(8, 64, 1024).half(),
                        touch=torch.randn(8, 16, 512).half(), instant=torch.randn(8, 2, 64).half(),
                        length=torch.tensor([31, 31, 31, 31, 8, 8, 8, 8]))
        cond, x1, noise = torch.randn(8, 8), torch.randn(8, 16, 8), torch.randn(8, 16, 8)
        ids = [[ep, t] for t in (36, 8) for ep in (5, 3, 8, 2)]
        model = AdaptiveReadout(mode)
        initial = capture_initial(model)
        if step:
            nn.init.normal_(model.out.weight, std=.01)
            for name in ("gate_h", "gate_f", "gate_q"):
                gate = getattr(model, name, None)
                if hasattr(gate, "mlp"):
                    nn.init.normal_(gate.mlp[-1].weight, std=.1)
                elif gate is not None:
                    nn.init.constant_(gate.logit, .7)
        return [probe(model, features, cond, x1, noise, tau, velocity_fn=_velocity,
                      ids=ids, step=step, initial=initial) for tau in (.9, .1, .5)]


@pytest.fixture(scope="module")
def full():
    return _grid("Full")


def _write(run, records, mode="Full", seed=0, step=8000):
    target = run / "train" / "recog07" / f"{mode}_s{seed}" / "probes" / f"step{step}.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(records, allow_nan=False))
    return target


def _plan(run, modes, seeds=(0,)):
    (run / "control").mkdir(parents=True)
    (run / "control/train_plan.csv").write_text(
        "task,mode,train_seed\n" + "".join(f"recog07,{m},{s}\n" for m in modes for s in seeds)
    )


def _read(out, name, **criteria):
    with (out / f"{name}.csv").open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in criteria.items())]


def test_gate_decomposition_saturation_and_progress():
    a = np.full((3, 8, 16), .5)
    bins = ["1/4"] * 4 + ["3/4"] * 4
    flat = report.gate_effects(a, bins)
    assert flat["near_constant"] and flat["window_share"] is None
    a += np.array([-.02, 0., .02])[:, None, None]
    a[:, 4:] += .1
    a[:, :, 8:] -= .2
    result = report.gate_effects(a, bins)
    assert result["position_sd"] == pytest.approx(.1)
    assert result["tau_sd"] == pytest.approx(np.std([-.02, 0., .02]))
    assert result["window_sd"] == pytest.approx(.05)
    assert result["progress_shift"] == pytest.approx(.1)
    assert result["interaction_sd"] < 1e-14
    assert sum(result[k + "_share"] for k in report.EFFECTS) == pytest.approx(1)
    a[0, :4, 6:] += .07
    assert report.gate_effects(a, bins)["interaction_share"] > 0
    sat = report.gate_stats(np.array([0., .05, .5, .95, 1.]))
    assert sat["low"] == sat["high"] == 2 and sat["saturated_fraction"] == .8


def test_all_modes_paired_endpoint_and_trajectory_checks(tmp_path, full):
    run, out = tmp_path / "run", tmp_path / "report"
    _plan(run, MODES)
    for mode in MODES:
        _write(run, full if mode == "Full" else _grid(mode), mode)
    _write(run, _grid("SD", 0), mode="SD", step=0)
    result = report.report(run, out)
    assert result["model_steps"] == {"ok": 11, "absent": 39}
    assert result["tau_records"] == {"ok": 33, "missing_file": 117}
    assert result["issues"] == 0 and not result["complete"]
    assert result["contrasts"] == {"ok": 11, "incomplete": 44}
    assert result["checks"]["verified_gate_summaries"] == 29
    rows = _read(out, "windows", mode="Full", step=8000, tau=0.1)
    assert [r["progress"] for r in rows] == ["3/4"] * 4 + ["1/4"] * 4
    assert float(rows[0]["gf"]) == pytest.approx(np.mean(full[1]["gates"]["gf"]["values"][0]))
    assert len(_read(out, "positions", mode="Full", tau=.5)) == 32
    assert len(_read(out, "updates", mode="Full")) == len(full[0]["updates"]["parameter_l2"])
    qkv = _read(out, "gradient_summary", mode="SD", step=0, space="attn_f.qkv")[0]
    assert qkv["cos"] == qkv["reversal_fraction"] == "" and qkv["cos_n"] == "0"
    z = _read(out, "gradient_summary", mode="Full", space="z", scope="window", progress="all")[0]
    assert z["cos_n"] == "24" and float(z["gate"]) > 0
    assert _read(out, "gradients", mode="Full", space="attn_q.qkv")[0]["cos"] == ""
    assert _read(out, "gradients", mode="SD", step=8000, space="attn_f.qkv")[0]["cos"] != ""
    models = {row["mode"]: row for row in _read(out, "models", step=8000)}
    assert models["DPX"]["query_correction"] == "" and models["DPX"]["extra_direct"] != ""
    assert models["V"]["direct"] == "" and models["NF"]["gf_mean"] == ""
    for comparison, expression in report.CONTRASTS.items():
        row, = _read(out, "contrasts", step=8000, contrast=comparison)
        assert float(row["loss"]) == pytest.approx(
            sum(coef * float(models[mode]["loss"]) for mode, coef in expression.items())
        )
    endpoint = json.loads((out / "endpoint.json").read_text())
    assert isinstance(endpoint["gradients_by_seed"][0]["gate"], float)
    assert endpoint["gates_by_seed"][0]["gate"] in report.GATES
    assert _read(out, "gate_trajectory", mode="SD", gate="gf")[0]["near_constant_all_four"] == ""
    assert report.verify(run, out) == result
    (out / "endpoint.json").write_text("{}")
    with pytest.raises(ValueError, match="endpoint"):
        report.verify(run, out)
    with pytest.raises(ValueError, match="new or empty"):
        report.report(run, out)


def test_missing_bad_duplicate_unpaired_and_changed_windows(tmp_path, full):
    run, out = tmp_path / "run", tmp_path / "out"
    _plan(run, ("Full", "DPX"), seeds=(0, 1, 2))
    bad = deepcopy(full)
    bad[0]["gates"]["gf"]["all"]["n"] = 42
    _write(run, [bad[0], bad[1], bad[1]], seed=0)
    _write(run, full, seed=1)
    dpx = _grid("DPX")
    for r in dpx:
        r["sha256"]["noise"] = "a" * 64
    _write(run, dpx, mode="DPX", seed=1)
    _write(run, full[:2], seed=2)
    dpx[0]["ids"][0][1] = 37
    _write(run, dpx, mode="DPX", seed=2)
    broken = _write(run, [], mode="DPX", seed=0)
    broken.write_text("[")
    result = report.report(run, out)
    assert result["tau_records"]["invalid"] == 4
    assert result["tau_records"]["duplicate_tau"] == 1
    assert result["tau_records"]["missing_tau"] == 2
    assert result["model_steps"]["partial"] == 1
    assert result["model_steps"]["input_mismatch"] == 1
    pair, = _read(out, "contrasts", seed=1, step=8000)
    assert pair["status"] == "unpaired" and pair["reason"] == "noise"
    assert not _read(out, "contrast_summary")
    assert len(_read(out, "windows", mode="Full", seed=2)) == 16
    assert not _read(out, "gate_effects", seed=2)


def test_full_grid_and_zero_coverage_cli(tmp_path, full, capsys):
    run, out = tmp_path / "run", tmp_path / "output"
    (run / "train").mkdir(parents=True)
    report.main(["--run", str(run), "--out", str(out)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["planned_models"] == 90 and summary["tau_records"]["missing_file"] == 1350
    _plan(run, ["Full"])
    for step in report.STEPS:
        data = _grid("Full", 0) if step == 0 else deepcopy(full)
        for r in data:
            r["step"] = step
        _write(run, data, step=step)
    out = tmp_path / "full"
    assert report.report(run, out)["complete"]
    assert _read(out, "gate_trajectory", gate="gf")[0]["trained_steps"] == "250|1000|4000|8000"
    report.main(["--run", str(run), "--out", str(out), "--verify"])
    assert json.loads(capsys.readouterr().out)["complete"]


def test_drift_quarantine_and_ratio_crosscheck(tmp_path, full):
    run, out = tmp_path / "run", tmp_path / "output"
    _plan(run, ["Full"], seeds=(0, 1, 2))
    _write(run, full)
    changed = deepcopy(full)
    for r in changed:
        r["sha256"]["x1"] = "a" * 64
    _write(run, changed, seed=1)
    changed[1]["gradients"]["z"]["batch"]["direct_over_second"] += 1
    _write(run, changed, seed=2)
    summary = report.report(run, out)
    assert summary["model_steps"]["fixed_input_drift"] == 2
    assert summary["tau_records"]["invalid"] == 1
    invalid, = _read(out, "coverage", status="invalid")
    assert "ratio" in invalid["reason"]
    assert len(_read(out, "windows")) == 64
    assert not _read(out, "mode_summary")
    assert not json.loads((out / "endpoint.json").read_text())["gates_by_seed"]
