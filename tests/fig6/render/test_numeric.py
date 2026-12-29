"""The synthetic probability fixtures here are never used to draw research outputs."""
from __future__ import annotations


import numpy as np
import pytest

from scripts.fig6.render import build, protocol as p, tables


def fixture_weights(n=16, nf=False):
    w = np.zeros((20, 8, n, 64), dtype="f8")
    w[:, :, :4, 1] = 1
    w[0, :, :4, :] = 0
    w[0, :, :4, 2] = 1
    w[:, :, 4:, 63] = 1
    x = dict(hist=w, cur=np.full((20, 8, n, 32), 1 / 32),
             tau=p.native_tau(), g_h=np.zeros((20, 16), dtype="f4"))
    if nf:
        x.update(q=np.full((20, 8, n, 16), 1 / 16), g_q=np.full((20, 16), .54, dtype="f4"))
    return x


def test_midpoint_and_support():
    assert p.history(48) == list(range(17, 48, 2))
    assert p.history(56) == list(range(25, 56, 2))
    assert all(27 in p.history(t)[:8] and 43 in p.history(t)[8:] for t in p.TIMES)
    assert p.native_tau().view("u4")[7] == 1051931444
    np.testing.assert_allclose(p.native_tau(), np.arange(20) / 20, atol=5e-8)
    with pytest.raises(ValueError):
        p.history(72)


def test_unweighted_means_and_layout():
    a = p.reduce_weights(fixture_weights(), "V", 16)
    assert a["main_hist"].shape == (2, 2, 4, 4)
    assert a["main_hist"][0, 0, 0, 1] == pytest.approx(.95)
    assert a["tau0_hist"][0, 0, 0, 2] == 1
    assert a["all16_hist"][1, 1, 3, 3] == pytest.approx(.75)
    assert a["main_cur"].shape == (2, 4, 4)
    assert a["main_cur"].sum() == 1
    assert "g_q" not in a and "main_q" not in a
    b = p.reduce_weights(fixture_weights(4, True), "NF", 4)
    assert b["main_q"].shape == (2, 8)
    assert not any(k.startswith("all16") for k in b)
    np.testing.assert_array_equal(a["main_hist"], b["main_hist"])


@pytest.mark.parametrize("field,value", [
    ("hist", float("nan")), ("cur", -1.), ("tau", .1), ("g_h", 1.01), ("g_q", -.01), ("q", .5)])
def test_bad_values_rejected(field, value):
    z = fixture_weights(4, True)
    z[field].flat[0] = value
    with pytest.raises(ValueError):
        p.reduce_weights(z, "NF", 4)


def test_inactive_branch_and_wrong_axis_rejected():
    with pytest.raises(ValueError, match="tactile"):
        p.reduce_weights(fixture_weights(4, True), "V", 4)
    x = fixture_weights()
    x["hist"] = x["hist"].transpose(0, 2, 1, 3)
    with pytest.raises(ValueError, match="FP64"):
        p.reduce_weights(x, "V", 16)


def test_total_variation_distinguishes_mass_and_location():
    a = np.zeros((2, 2, 4, 4))
    a[0, 0, 0, 0] = .20
    a[1, 1, 3, 3] = .80
    b = a.copy()
    b[0, 0, 0, 0] = .60
    b[1, 1, 3, 3] = .40
    assert p.distance(a, b) == pytest.approx((.4, 0))
    b = a.copy()
    b[0, 0, 0, 0] = 0
    b[0, 0, 0, 1] = .2
    assert p.distance(a, b) == pytest.approx((.2, 1))
    b[0, 0, 0, 1] = 1e-15
    b[1, 1, 3, 3] = 1 - 1e-15
    assert p.distance(a, b)[1] is None


def test_roi_edges_exclusions_and_window_specific_eligibility():
    def item(center):
        return dict(center_xy=center, visible=True, stable=True)
    ref = dict(target=item([64, 192]), distractor=item([63.9999, 192]))
    roi = dict(agent=dict(t027=ref), valid_for_comparison=False,
               windows={"t048": dict(valid_for_comparison=True), "t052": dict(valid_for_comparison=False)})
    places, why = p.roi_metrics(roi, 48)
    assert why == "valid" and places == {"target": (3, 1), "distractor": (3, 0)}
    assert p.roi_metrics(roi, 52)[0] is None
    row = p.metrics(np.ones((2, 2, 4, 4)) / 64, places)
    assert row["target"] == 1 / 64 and row["target_cond"] == 1 / 16
    ref["target"]["stable"] = False
    assert p.roi_metrics(roi, 48)[0] is None
    ref["target"]["center_xy"] = [63, 203]
    assert p.roi_metrics(roi, 48)[1] == "same_cell"
    ref["target"]["visible"] = False
    assert p.roi_metrics(roi, 48)[0] is None
    with pytest.raises(ValueError):
        p.cell([256, 0])


def test_invalid_pairings_never_produce_a_signed_map():
    v = dict(verified=True, self_verified=True, complete=True, role="self", archive_key="example",
             request_t=48, train_seed=2, source_mode="V", common_sha256={"noise": "a"})
    nf = dict(v, role="cross")
    assert p.pair_status(v, nf) == "paired"
    for bad in (dict(complete=False), dict(verified=False), dict(role="self"), dict(train_seed=1),
                dict(request_t=52), dict(archive_key="other"), dict(common_sha256={"noise": "b"})):
        status = p.pair_status(v, dict(nf, **bad))
        assert status != "paired"
        assert "diff" not in p.estimate_maps(dict(status=status))
    assert p.pair_status(dict(v, self_verified=False), nf) == "source_not_reproduced"
    assert p.pair_status(v, None) == "missing_NF"


def test_signed_difference_time_and_global_limits():
    tr = dict(archive_key="example", scene="1", train_seed="2", source_mode="V")
    def observation(v, nf):
        def block(mass):
            a = np.zeros((2, 2, 4, 4))
            a[0, 0, 1, 1], a[1, 1, 2, 3] = mass, 1 - mass
            return dict(main_hist=a, main_cur=np.ones((2, 4, 4)) / 32)
        return dict(status="paired", blocks={}, V=block(v), NF=block(nf))
    a, b = observation(.2, .4), observation(.3, .121)
    aa = tables.compare(tr, 48, a, {}, "main")
    bb = tables.compare(tr, 52, b, {}, "main")
    assert aa["NF_minus_V_E"] == pytest.approx(.2)
    assert p.estimate_maps(b)["diff"]["hist"][0, 0, 1, 1] == pytest.approx(-.179)
    delta = tables.changes(aa, bb)
    assert delta["V_E"] == pytest.approx(.1)
    assert delta["NF_E"] == pytest.approx(-.279)
    assert delta["NF_minus_V_E"] == pytest.approx(-.379)
    assert delta["source_E"] == pytest.approx(.1)
    assert tables.changes(aa, dict(bb, paired=0))["NF_minus_V_E"] is None
    with pytest.raises(ValueError):
        tables.changes(aa, dict(bb, archive_key="elsewhere"))
    limits, _ = p.freeze_limits({1: a, 2: b}, {})
    assert limits == {"weights": 88, "difference": 20.5}
    with pytest.raises(ValueError):
        p.freeze_limits({1: a, 2: b}, {"weights": 87})
    assert p.freeze_limits({1: dict(a, status="partial")}, {})[0]["difference"] is None


def test_nested_means_and_denominators():
    def point(scene, seed, source, x, ok):
        return dict(scene=scene, train_seed=seed, source_mode=source, value=x, paired=ok)
    rows = [point(1, 0, "V", 1., 1), point(1, 0, "NF", .7, 1), point(1, 1, "V", .1, 1),
            point(2, 0, "NF", -.4, 1), point(3, 0, "NF", 1, 0), point(4, 1, "V", None, 0)]
    s = tables.summarize(rows, "value", paired=True)
    assert s["value"] == pytest.approx((((1 + .7) / 2 + .1) / 2 - .4) / 2)
    assert s["trajectory_mean"] == pytest.approx(.35)
    assert (s["n_tracks"], s["n_groups"], s["n_scenes"], s["scenes_planned"]) == (4, 3, 2, 4)
    assert (s["positive"], s["negative"], s["zero"]) == (3, 1, 0)
    assert tables.summarize(rows[4:], "value", paired=True)["value"] is None


def test_gate_provenance_and_timing():
    tr = dict(archive_key="example", scene="1", train_seed="2", source_mode="NF")
    obs = {"gates": np.zeros((20, 16, 3), dtype="f4")}
    obs["gates"][:, 0, 1] = 1
    rows = list(tables.source_gates(tr, 56, obs, "NF"))
    assert rows[0]["g_q"] == .25 and rows[0]["g_q_all16"] == .0625
    assert all(r["tau_logged"] is None and r["clock"] == "derived" for r in rows)
    obs["NF"] = dict(tau=p.native_tau())
    assert list(tables.source_gates(tr, 52, obs, "NF"))[7]["tau_logged"] == float(p.native_tau()[7])
    assert not list(tables.source_gates(dict(tr, source_mode="V"), 48, {}, "NF"))


def test_signed_projection_rejects_wrong_input_and_incomplete_manifest(tmp_path):
    packet = dict(rgb=np.array([2], "u1"), state=np.array([3], "f4"), length=np.array(31),
                  noise=np.array([4], "f4"), touch=np.array([5], "u1"))
    common = {k: p.fingerprint(packet[k]) for k in ("rgb", "state", "length", "noise")}
    job = dict(archive_key="example", request_t="52", source_mode="V", replay_mode="NF",
               train_seed="1", scene="1", role="cross", job_id="example", replay_checkpoint_sha256="x")
    folder = tmp_path / "example"
    folder.mkdir()
    values = fixture_weights(16, True)
    np.savez(folder / "weights.npz", **values)
    meta = dict(job, complete=True, verified=True, self_verified=True, origin="forward", n_positions=16,
                common_sha256=common, touch_sha256=p.fingerprint(packet["touch"]),
                revision=build.DEPLOYMENT, package_sha256=build.PACKAGE, response={"exact": True},
                files={"weights.npz": p.sha(folder / "weights.npz")}, velocity_calls=20, gates_positions=16,
                unit="probability", camera_order=["agent", "wrist"], finger_order=["left", "right"],
                historical_axes=["camera", "slot", "row", "column"],
                weight_axes=["velocity_call", "head", "action_position", "token"])
    p.save(folder / "metadata.json", meta)
    assert build.projection(tmp_path, job, packet) == (None, None)
    (folder / "READY").write_text(p.sha(folder / "metadata.json"))
    assert build.projection(tmp_path, job, packet)[0]["complete"]
    for key in ("noise", "rgb", "state", "touch"):
        with pytest.raises(ValueError):
            build.projection(tmp_path, job, dict(packet, **{key: packet[key] + 1}))
    for key, value in (("request_t", "48"), ("train_seed", "2"), ("source_mode", "NF")):
        with pytest.raises(ValueError):
            build.projection(tmp_path, dict(job, **{key: value}), packet)
    (folder / "weights.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        build.projection(tmp_path, job, packet)


def test_changed_or_unsafe_portable_input(tmp_path):
    target = tmp_path / "index.json"
    p.save(target, dict(version=1, files={"../data": "invalid"}, tracks=[]))
    (tmp_path / "READY").write_text(p.sha(target))
    with pytest.raises(ValueError, match="compact source"):
        tables.load(tmp_path)
    p.save(target, {})
    with pytest.raises(ValueError, match="index changed"):
        tables.load(tmp_path)
