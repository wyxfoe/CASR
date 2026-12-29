from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.casr_st.features.natural import capture, schedule, trace, verify


@pytest.mark.parametrize("mode,n", [("V", 1), ("D", 2), ("NF", 4)])
def test_independent_qkv_checks_collapsed_and_varying_memory(mode, n, sample_trace):
    x = sample_trace(mode, n)
    varying = np.repeat(x["current_k"], 20, axis=0)
    varying[18, 7] *= -1
    native, _ = trace.read_maps(x, mode, n)
    stats = verify.check_maps(x, native, mode, n)
    assert max(row["max_weight_error"] for row in stats.values()) < 1e-12
    assert all(len(row["by_call_max_abs"]) == 20 for row in stats.values())
    for k in ("current_q", "history_v", "current_out"):
        with pytest.raises(ValueError, match="independent WV"):
            verify.check_maps(dict(x, **{k: -x[k]}), native, mode, n)
    with pytest.raises(ValueError, match="independent WV"):
        verify.check_maps(dict(x, current_k=varying), native, mode, n)
    with pytest.raises(ValueError, match="independent QK"):
        verify.check_maps(x, dict(native, history=native["history"][..., ::-1]), mode, n)
    with pytest.raises(ValueError, match="conditional spatial"):
        verify.check_maps(x, dict(native, conditional=native["conditional"].swapaxes(-1, -2)), mode, n)
    with pytest.raises(ValueError, match="changed native"):
        verify.check_maps(x, dict(native, gates=native["gates"] + 1), mode, n)


def test_compaction_cannot_discard_changed_last_key_or_negative_zero(sample_trace):
    x = sample_trace("NF")
    reply = {k: x[k] for k in trace.OUTPUTS}
    raw = {}
    for name, v in x.items():
        if name in reply:
            continue
        if name.endswith(("_k", "_v")):
            raw[name] = np.repeat(v, 20, axis=0)
        elif v.ndim == 3:
            raw[name] = np.tile(v, (1, 4, 1))
        else:
            raw[name] = v
    raw["history_k"][-1, -1, 9] *= -1
    raw["touch_v"][:, 0, 0] = 0
    raw["touch_v"][-1, 0, 0] = -0.
    saved = trace.compact(raw, reply, "NF", 4)
    assert len(saved["history_k"]) == len(saved["touch_v"]) == 20
    assert len(saved["current_v"]) == 1
    assert saved["touch_v"].tobytes() == raw["touch_v"].tobytes()
    assert saved["history_k"].tobytes() == raw["history_k"].tobytes()


@pytest.mark.parametrize("wrong_gate", [True, False])
def test_cpu_packet_to_sealed_audit_with_mismatch_retention(tmp_path, monkeypatch, sample_trace, wrong_gate):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts"))
    import adaptive_policy

    args = SimpleNamespace(packets=tmp_path / "p", captures=tmp_path / "c", out=tmp_path / "out")
    meta = dict(mode="D", seed=2, scene=9000, key="T_999")
    n, t = 2, 48
    row = dict(meta, executed=str(n), events="choice", t=str(t), source="natural_replay",
               history_source_indices="|".join(map(str, range(t-31, t, 2))))
    x = dict(sample_trace("D", n), noise=adaptive_policy.keyed_noise("recog07", 9000, t, 0).numpy())
    expected = {k: x[k].copy() for k in trace.OUTPUTS}
    if wrong_gate:
        expected["gates"][-1, 15, 0] = 0
    packet = {k: np.zeros(shape, dtype) for k, (dtype, shape) in schedule.inputs("D").items()}
    packet["length"][...] = 31
    record = dict(t=t, executed=n, history=list(range(t-31, t, 2)), touch=list(range(t-31, t+1)),
                  events=row["events"], inputs={k: trace.fingerprint(v) for k, v in packet.items()},
                  outputs={k: trace.fingerprint(v) for k, v in expected.items()})
    folder = args.packets / meta["key"]
    with schedule.publish(folder, dict(meta, kind="natural_packets", requests=[record], reused_ticks=[])) as w:
        np.savez_compressed(w / "t048.npz", **packet, **expected)
    header = capture.capture_header(meta, record, folder)
    checks = trace.response(x, expected, record)
    maps, errors = trace.read_maps(x, "D", n)
    with schedule.publish(args.captures / meta["key"] / "t048", dict(header, **checks, reconstruction=errors)) as w:
        np.savez_compressed(w / "trace.npz", **x)
        np.savez_compressed(w / "attention.npz", **maps)
    case, = verify.read_new(args, meta, [row])
    status = "replay_mismatch" if wrong_gate else "exact"
    assert verify.audit_case(args.out, meta, *case) == status
    assert verify.audit_case(args.out, meta, *case) == status
    out = schedule.verified(args.out / meta["key"] / "t048", dict(status=status))
    assert out["differences"]["gates"]["issued_max_abs"] == 0
    assert out["differences"]["gates"]["exact"] is not wrong_gate
    with pytest.raises(ValueError, match="independent FM seed"):
        verify.audit_case(args.out, dict(meta, scene=9001), *case)
