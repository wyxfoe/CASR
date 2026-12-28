"""Synthetic vectors, CPU random draws and gate products only."""
import hashlib
import json

import numpy as np
import pytest

from adaptive_audit.core import array_sha
from adaptive_audit.gradients import geometry, spaces
from adaptive_audit.mechanism import forward, gate_effects, updates
from adaptive_audit.rollouts import gate_stats, noise_digest


def test_shared_and_independent_spaces():
    assert spaces("SD")["attn_f"] == {"direct", "second"}
    assert "shared_a" in spaces("SS") and "gate_q" not in spaces("SS")["z"]
    assert spaces("IS")["attn_q"] == {"second"}
    assert spaces("Full")["attn_f"] == {"direct"}
    assert spaces("Full")["z"] == {"direct", "second", "gate_f", "gate_q"}
    assert spaces("POS")["h_read"] == {"direct", "second", "base"}
    assert "z" not in spaces("V") and "attn_f" not in spaces("NF")


def test_gradient_projection_and_zero_signal():
    routes = {"direct", "second"}
    a = dict(direct=2., second=1., gate=0., fixed=1., full=1., dot=-2., cos=-1.,
             direct_over_second=2., sum_cos_second=-1., sum_cos_direct=1.,
             full_cos_second=-1., full_cos_direct=1., add_error_l2=0., add_error_rel=0.)
    assert geometry(a, routes)["fixed_pair_opposes_second"]
    with pytest.raises(ValueError, match="dot product"):
        geometry(dict(a, dot=3.), routes)
    b = {k: None if "cos" in k or "_over_" in k else 0. for k in a}
    assert geometry(b, routes)["fixed_pair_opposes_direct"] is None
    with pytest.raises(ValueError, match="undefined"):
        geometry(dict(b, cos=0.), routes)
    del b["second"]
    with pytest.raises(ValueError, match="cross-space"):
        geometry(b, {"direct"})


def test_probe_main_effects_and_threshold_rounding():
    x = np.full((3, 8, 16), .5)
    assert gate_effects(x)["action_share"] is None
    x[1] = .3
    x[2] = .7
    assert gate_effects(x)["tau_share"] == pytest.approx(1)
    assert gate_effects(x)["window_share"] == pytest.approx(0)
    x = np.array([.05, .95, .5], np.float32)
    assert gate_stats(x)["le_005"] == gate_stats(x)["ge_095"] == 1


def test_dpx_is_double_gated():
    half = np.full((8, 16), .5)
    stats = dict(**gate_stats(half), p25=.5, p75=.5)
    gates = {k: dict(values=half, all=stats, active=stats) for k in ("gf", "gq", "gh")}
    norms = {k: half for k in ("a", "c", "h", "x", "f", "q", "y", "r_valid", "u")}
    norms.update(delta=half*0, direct=half/2, history_visual=half/2, extra_direct=half/4)
    z = dict(gates=gates, norms=norms)
    key = dict(mode="DPX", step=0)
    assert forward(z, key)[1]["extra_direct_mean_l2"] == .125
    norms["extra_direct"] = half/2
    with pytest.raises(ValueError, match="extra_direct"):
        forward(z, key)


def test_update_geometry_and_noise():
    torch = pytest.importorskip("torch")
    table = {"casr.x": dict(initial=0., change=3., relative=None),
             "memory.y": dict(initial=2., change=4., relative=2.)}
    z = dict(updates=dict(change_l2=5., parameter_l2=table))
    model = dict(_init=dict.fromkeys(table))
    assert updates(z, model, 250)["readout_change_l2"] == 3.
    with pytest.raises(ValueError, match="initial"):
        updates(z, model, 0)
    payload = json.dumps([0, "ep007", 31, "sample"]).encode()
    seed = int(hashlib.sha256(payload).hexdigest()[:16], 16)
    x = torch.randn((16, 8), generator=torch.Generator(device="cpu").manual_seed(seed), device="cpu")
    assert noise_digest("cap", 7, 31) == array_sha(x.numpy())


def test_capacity_and_activity_reconstruction():
    from adaptive_audit.capacity import capacity_deltas, check_capacity, tensor_sizes
    from adaptive_audit.core import TM

    sizes = tensor_sizes(TM, "Full")
    n = sum(sizes.values())
    assert n == 25109387 and tensor_sizes(TM, "DPX") == sizes
    assert sum(tensor_sizes("gauze", "Full").values()) == n-512
    hashes = {k: hashlib.sha256(bytes(size*4)).hexdigest() if k.startswith("casr.") else "f"*64
              for k, size in sizes.items()}
    info = dict(task=TM, mode="Full", init_tensors=hashes)
    seen = dict(connected=n, n_active=n-512, no_signal=["casr.out.bias"])
    done = dict(params=n, trainable=n, states=len(sizes), activity={"1": seen})
    assert check_capacity(info, done)["casr_params"] == 4864899
    seen["n_active"] += 1
    with pytest.raises(ValueError, match="n_active"):
        check_capacity(info, done)
    hashes["casr.gate_q.mlp.2.weight"] = "e"*64
    with pytest.raises(ValueError, match="nonzero"):
        check_capacity(info, done)
    models = {(TM, m, 0): dict.fromkeys(("params", "trainable", "n_active_8000", "casr_params"),
                                         sum(tensor_sizes(TM, m).values())) for m in ("IS", "SS")}
    assert capacity_deltas(models)[0]["params_delta"] == 787968


def test_gate_trajectory_needs_all_post_init_steps():
    from adaptive_audit.mechanism import trajectories
    from adaptive_audit.rollouts import variation
    rows = [dict(task="cap", mode="Full", seed=0, step=k, gate="gh", mean=.25, span=.001,
                 near_constant=True, saturated_fraction=0.) for k in (0, 250, 1000, 4000, 8000)]
    assert trajectories(rows[:-1])[0]["near_constant_all_four"] is None
    assert trajectories(rows)[0]["near_constant_all_four"] is True
    x = np.broadcast_to(np.arange(20)[None, :, None]/20, (5, 20, 16))
    effects = variation(x, ("request_t", "tau", "action"))
    assert effects["tau_share"] == pytest.approx(1.) and effects["action_share"] == pytest.approx(0.)
