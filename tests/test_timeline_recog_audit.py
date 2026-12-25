"""Synthetic timing, scope and image checks. No external episodes, weights or policy calls."""
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from timeline_recog_clock import aligned_t, audit_window, tick
from timeline_recog_collect import contacts, policy_pad, spans
from timeline_recog_events import commitment, match_image, relevant, req, tactile_series
from timeline_recog_geometry import SEARCH_TO_SLOT, contact_slot
from timeline_recog_inputs import CAPS, atomic, check_hash, load_dev, sha, write_json
from timeline_recog_pixels import POSITION, binocular, consensus, dual_scale, inspect


def test_same_tick_and_fifth_sample():
    assert tick("2.40") == 240
    assert aligned_t(240) == 48 and aligned_t(241) == 52
    assert req(48, 49) == 48 and req(49, 52) is None
    with pytest.raises(ValueError):
        tick("2.345")


def test_proxy_grid_padding_and_phase():
    cfg = dict(offsets=[-24, -16, -8, 0], T=4, d=8, group=2)
    at_48 = audit_window(160, 234, cfg)
    assert at_48["frames"] == "[24, 32, 40, 48]"
    assert at_48["frame_mod4"] == "[0]" and at_48["shared_previous"] == 0
    assert at_48["sample_approach"] == 1 and at_48["two_post"] == 0
    at_4 = audit_window(0, 19, cfg)
    assert at_4["unique"] == 2 and at_4["padded"] == 3
    with pytest.raises(ValueError):
        audit_window(0, 19, dict(cfg, offsets=[-24, -16, -8, 1]))


def force_example():
    gel = np.zeros((11, 5, 2, 3, 3))
    gel[0] = 100  # prehistory must not be a new event
    signals = gel[1:].reshape(-1, 2, 3, 3)
    signals[0:4, 0, 0, 0] = .01
    signals[5:10, 0, 0, 0] = .01
    signals[19:24, :, 0, 1] = -.01
    signals[34:39, 1, 0, 0] = .01
    signals[11:16, 1, 1, 1] = .2
    return gel


def test_force_dwell_gap_and_distinct_caps():
    events = contacts(force_example())
    assert len(events) == 3
    assert [r["cap"] for r in events] == [CAPS[0], CAPS[1], CAPS[0]]
    assert events[0]["first_touch_tick"] == 6
    assert events[0]["confirm_tick"] == 10
    assert events[0]["last_tick"] == 24
    assert events[0]["bilateral_tick"] == 20
    assert events[-1]["bilateral_tick"] is None
    assert spans([False, True, True], 2) == [(1, 3)]


def test_image_requires_two_fresh_same_side_observations_and_force():
    z = dict(touch=np.zeros((40, 2, 28, 16), np.uint8), gel=np.zeros((40, 5, 2, 3, 3)))
    z["case"] = np.zeros_like(z["gel"])
    force = np.zeros((39*5, 2, 3), bool)
    force[96:107, 0, 0] = True
    e = dict(first_touch_tick=97, last_tick=107, confirm_tick=101, cap=CAPS[0])
    assert match_image(e, force, None, 40)["tactile_reliable"] == -1
    z["touch"][20:22, 1] = 10
    assert match_image(e, force, tactile_series(z), 40)["first_read_t"] is None
    z["touch"][20, 0] = 10
    assert match_image(e, force, tactile_series(z), 40)["first_read_t"] is None
    z["touch"][21, 0] = 10
    ev = match_image(e, force, tactile_series(z), 40)
    assert (ev["touch_frame"], ev["touch_confirm_frame"], ev["t"]) == (20, 21, 24)
    z["touch"][13:20, 0] = 10
    assert match_image(e, force, tactile_series(z), 40)["first_read_t"] is None
    z["gel"][0] = 1
    assert match_image(e, force, tactile_series(z), 40)["tactile_reliable"] == -1


def test_policy_tactile_rgb_orientation():
    a = np.zeros((240, 320, 3), np.uint8)
    a[..., 0] = 255
    result = policy_pad(a)
    assert result.shape == (28, 16) and (result == 76).all()


def test_generation_precedes_observed_rise():
    raw = np.zeros((40, 8))
    raw[:, -1] = -1
    raw[27:, -1] = 1
    z = dict(raw=raw)
    fk = {k: np.zeros((40, 3)) for k in ("actual", "raw", "sent")}
    fk["raw"][21:25, 2] = [2, 5, 9, 13]
    fk["raw"][25:, 2] = 16
    fk["actual"][29:, 2] = 20
    x = commitment(z, fk, dict(first_touch_tick=91), 40, 40)
    assert x["raw_rise15_frame"] == 25 and x["observed_rise15_frame"] == 29
    assert x["commit_frame"] == 21 and x["last_adjustable_t"] == 20
    assert x["command_request_t"] == 20
    z["post_contact_match"] = np.r_[np.full(19, -1), np.ones(21)]
    y = commitment(z, fk, dict(first_touch_tick=91), 40, 40)
    assert y["last_adjustable_t"] == 16 and y["commit_reason"] == "teacher_match"
    assert commitment(dict(raw=raw), fk, dict(first_touch_tick=91), 20, 40)["last_adjustable_t"] is None


def test_relevance_does_not_depend_on_winner_or_next_choice():
    assert relevant(1, CAPS[0], set())[0] == ["position_s0", "position_s2"]
    assert relevant(1, CAPS[0], {0})[0] == ["position_s2"]
    assert relevant(1, CAPS[1], {0})[0] == ["position_s1"]
    assert not relevant(None, CAPS[1], set())[0]
    assert not relevant(1, CAPS[2], {None})[0]


def test_assignment_requires_agreement_with_fk():
    assert SEARCH_TO_SLOT == (0, 2, 1)
    z = dict(slot=np.ones(4, int))
    event = dict(first_touch_tick=5)
    fk = dict(roots=np.tile(np.array([[0, 0, 0], [120, 0, 0], [60, 130, 0]]), (4, 1, 1)),
              actual=np.tile([60, 130, 0], (4, 1)))
    assert contact_slot(fk, z, event, 1)[0] == 2
    z["slot"][1] = 2
    assert contact_slot(fk, z, event, 1)[0] is None


def test_pixels_are_required_even_with_exact_geometry():
    blank = np.zeros((448, 448, 3), np.uint8)
    geom = np.array([[90, 80, 40, .5], [170, 90, 40, .5], [200, 240, 40, .5], [20, 20, 50, .5]], float)
    assert dual_scale(None, geom)[POSITION[0]][0] == -1
    assert dual_scale(blank, geom)[POSITION[0]][0] == 0
    assert inspect(blank, None)["layout"][0] == -1
    for i in range(3):
        cv2.circle(blank, tuple(geom[i, :2].astype(int)), 20, (158, 195, 204), -1)
    scores = dual_scale(blank, geom)
    assert scores["layout"][0] == 1
    assert scores[POSITION[0]][:3] == (1, 1, 1)
    assert scores["surface_s0"][0] == -1
    assert consensus(1, 0) == consensus(1, -1) == -1


@pytest.mark.parametrize("a,b,c", [(1, -1, 1), (0, 0, 0), (-1, 0, -1), (-1, -1, -1)])
def test_both_views_needed_for_absence(a, b, c):
    assert binocular(a, b) == binocular(b, a) == c


def test_atomic_refuses_duplicate_or_incomplete_and_wrong_hash(tmp_path):
    p = tmp_path/"ready.json"
    with pytest.raises(RuntimeError):
        with atomic(p) as f:
            f.write("incomplete")
            raise RuntimeError
    assert not p.exists()
    write_json(p, {"ready": True})
    digest = sha(p)
    with pytest.raises(FileExistsError):
        write_json(p, {"ready": False})
    assert sha(p) == digest
    with pytest.raises(ValueError):
        check_hash(p, "0"*64)


def test_nominal_gate_before_open(tmp_path):
    with pytest.raises(ValueError):
        load_dev(tmp_path, tmp_path, dict(split="dev", policy="act", scene=9000, n_frames=1))


def test_expert_scope_denies_unlisted_before_loading(tmp_path, monkeypatch):
    import timeline_recog_inputs as inputs
    monkeypatch.setattr(inputs, "protocol", lambda *_: {"allowed_recog": {"train": [], "val": []}})
    for split in ("test", "train", "val"):
        with pytest.raises(ValueError, match="sealed or invalid"):
            inputs.load_expert(tmp_path, tmp_path, dict(split=split, episode="recog/07/fake"))


def test_no_future_event_can_confirm_an_earlier_lift():
    from timeline_recog_audit import bounded_first, frame_number
    mask = np.array([1, 1, 0, 1, 1, 1, 1], bool)
    assert bounded_first(mask, 0, 5) is None
    assert bounded_first(mask, 0, 6) == 3
    assert bounded_first(mask, 4, 7) == 4
    assert frame_number(.25, 4, 5) is None
    assert frame_number(.25, 5, 6) == 5
    assert frame_number("", 0, 6) is None


def test_tilt_cannot_certify_box_clearance_from_root_alone():
    from timeline_recog_audit import lift_masks
    objects = np.zeros((4, 7))
    objects[:, 3] = 1
    objects[1:, 2] = .020
    objects[2, 3:7] = [np.sqrt(.5), 0, np.sqrt(.5), 0]
    root, box = lift_masks(objects, objects[:, :3]*1000, np.array([0, 1, 1, 0], bool))
    assert root.tolist() == [False, True, True, False]
    assert box.tolist() == [False, True, False, False]


def test_image_association_uses_same_pad_and_never_forces_an_identity():
    from timeline_recog_audit import image_identity
    z = dict(gel=np.zeros((24, 5, 2, 3, 3)))
    series = dict(valid=True, runs=[[(17, 21)], []])
    z["gel"][17, :, 1, 0] = 1
    assert image_identity(z, series)[1] == ()
    z["gel"][18, :, 0, 1] = 1
    assert image_identity(z, series) == (17, (CAPS[1],), "same_pad_load")
    z["gel"][16, :, 0, 2] = 1
    assert image_identity(z, series) == (17, CAPS[1:], "ambiguous_or_no_load")
    assert image_identity(z, None)[0] is None


def test_surface_details_never_name_a_surface():
    from timeline_recog_pixels import rib_support
    gray = np.zeros((256, 256), np.uint8)
    gray[6] = 30
    mask = np.full_like(gray, 255)
    bounds = (1, 1, 12, 12, 144, 7, 7)
    assert rib_support(gray, mask, bounds, 1)[0] == -1
    gray[9] = 30
    assert rib_support(gray, mask, bounds, 1)[:2] == (1, "parallel_ridge_detail_only")
    assert rib_support(gray, mask, bounds, -1)[0] == -1


def test_interval_roundtrip_preserves_one_unknown_camera(tmp_path):
    from timeline_recog_inputs import write_csv
    from timeline_recog_seal import verify_intervals
    prefix = dict(event_id="sample", cue="position_s0")
    streams = (("agentview", 0), ("wristview", -1), ("either", -1))
    for joint in (0, -1):
        folder = tmp_path/str(joint)
        table = [dict(**prefix, start=2, stop=4, first_frame=2, last_frame=3,
                      view=k, visible=v if k != "either" else joint) for k, v in streams]
        write_csv(folder/"intervals.csv", table)
        write_csv(folder/"visibility.csv", [dict(**prefix, frame=i, view=k, visible=v)
                                           for i in (2, 3) for k, v in streams[:2]])
        if joint == 0:
            with pytest.raises(ValueError, match="invalid joint"):
                verify_intervals(folder)
        else:
            assert verify_intervals(folder) == 6
