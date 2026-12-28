"""Small CPU fixtures. No raw frames, training packages or simulator."""
import csv
from fractions import Fraction
import json

import numpy as np
import pytest

import adaptive_plan as plan
import adaptive_videos as v


def block(queue, scene, seed, order, results):
    # Deliberately place the rival first in every pair.
    return [dict(queue=queue, task=v.SCENES[queue][0], mode=m, scene=scene, seed=seed,
                 order=order+i, success=success, steps=3, status="verified")
            for i, (m, success) in enumerate(zip((v.RIVALS[queue], "Full"), reversed(results)))]


def test_plan_order_all_seeds_split_ties_and_keep_first_even_without_media():
    rows = []
    for i, result in enumerate(((True, False), (False, False), (True, True), (False, True), (True, False))):
        rows += block("T2", 9100+i//3, (i+2) % 3, i*10, result)
    rows[0]["status"] = "pending"
    rows += block("U1", 8801, 0, 600, (False, True))
    rows += block("U1", 8800, 1, 620, (False, True))
    rows += [dict(queue="T1", mode="Full", seed=0, scene=9000, order=99, status="pending")]
    selection = v.select_pairs(rows[::-1])
    t, u = selection["T2"], selection["U1"]
    assert t["counts"] == dict(win=2, both_success=1, both_failure=1, loss=1)
    assert t["paired"] == t["reset_unknown"] == 5
    assert t["first"] == dict(win=0, both_success=2, both_failure=1, loss=3)
    assert u["counts"]["loss"] == 2 and u["modes"] == ["Full", "D"]
    cases = {(j["queue"], j["kind"]): j for j in v.comparisons(rows, selection)}
    assert cases["T2", "win"]["seed"] == 2 and cases["T2", "win"]["status"] == "pending"
    assert cases["T2", "win"]["orders"] == [1, 0]
    assert cases["U1", "loss"]["scene"] == 8801 and cases["U1", "win"]["status"] == "absent"


def test_no_cross_seed_pair_and_provisional_when_earlier_receipt_missing():
    rows = block("U1", 8801, 0, 600, (False, False))
    rows[0]["seed"] = 2
    rows += block("U1", 8800, 0, 612, (True, True))
    selected = v.select_pairs(rows)
    group = selected["U1"]
    assert (group["paired"], group["missing"], group["first"]["both_failure"]) == (1, 2, None)
    jobs = {j["kind"]: j for j in v.comparisons(rows, selected) if j["queue"] == "U1"}
    assert jobs["both_success"]["provisional"] and jobs["both_failure"]["status"] == "pending"
    with pytest.raises(ValueError, match="duplicate"):
        v.select_pairs(rows + [rows[0]])


def test_fixed_pages_have_shared_end_and_all_modes():
    rows = [dict(queue="T1", task=v.TM, scene=9000, seed=0, mode=m, order=i, status="verified",
                 steps=9 if m == "POS" else 3) for i, m in enumerate(plan.TASKS[v.TM])]
    pages = [job for job in v.comparisons(rows, {}) if job["status"] == "ready"]
    assert len(pages) == 2 and all(p["last_state"] == 9 for p in pages)
    assert all(len(p["orders"]) <= 6 for p in pages)
    assert set().union(*(set(p["orders"]) for p in pages)) == set(range(10))
    assert all([rows[i]["mode"] for i in p["orders"][:2]] == ["Full", "DPX"] for p in pages)


def lab_state(sign=1):
    return dict(q=[0.]*9, **{k: [0., 0., 0., sign, 0., 0., 0.] for k in ("item", "ee", "green", "orange")})


def test_strict_counts_sign_equivalence_and_mismatched_start():
    rows = block("U1", 8801, 0, 600, (True, False)) + block("U1", 8801, 1, 604, (False, True))
    for i, row in enumerate(rows):
        row["state"] = dict(initial=lab_state((-1)**i))
    rows[2]["state"]["initial"]["q"][1] = .002
    g = v.select_pairs(rows)["U1"]
    assert (g["strict_counts"]["win"], g["strict_counts"]["loss"], g["counts"]["loss"]) == (1, 0, 1)
    assert g["pairs"][1]["initial"]["arm_max_mrad"] == pytest.approx(2)
    assert g["pairs"][1]["initial"]["item_quat_max_abs"] == 0


def test_tac_both_reset_and_first_state_required_for_strict_pair():
    def state():
        a = dict(joints=[0.]*9, velocity=[0.]*9, objects=[[0.]*13]*3,
                 destination=[0.]*13, robot_base=[0.]*13, ee=[0.]*7)
        a["destination"][3] = 1.
        return a
    x, y = (dict(reset=state(), initial=state()) for _ in range(2))
    y["reset"]["destination"][3] = -1.
    assert v.state_delta(v.TM, x, y)["strict_pair"]
    y["initial"]["objects"][1][0] += 1e-6
    assert not v.state_delta(v.TM, x, y)["strict_pair"]
    assert v.state_delta(v.TM, x, None)["strict_pair"] is None


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "fixture"
    c = root / "control"
    c.mkdir(parents=True)
    scenes = dict(scenes=[dict(scene=i) for i in v.T1 + v.T2], t2_target_slots=[8, 7, 0])
    protocol = plan.protocol(root.name, scenes, "fixture")
    train, rollout = plan.make_plans(protocol, scenes)
    (c / "protocol.json").write_bytes(plan.encoded(protocol))
    (c / "scenes.json").write_bytes(plan.encoded(scenes))
    (c / "train_plan.csv").write_bytes(plan.tabulate(train))
    (c / "rollout_plan.csv").write_bytes(plan.tabulate(rollout[::-1]))
    (c / "frozen.json").write_bytes(plan.encoded({name: plan.sha(c/name) for name in v.CONTROL}))
    return root


def test_signed_grid_uses_order_not_csv_iteration_and_rejects_modification(run):
    rows, _ = v.frozen_plan(run)
    assert len(rows) == 660 and rows[150]["seed"] == 2 and rows[600]["scene"] == 8801
    (run / "control/rollout_plan.csv").write_text("oops")
    with pytest.raises(ValueError, match="frozen"):
        v.frozen_plan(run)


def make_clip(path, n, fps):
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt, stream.thread_count = 96, 54, "yuv420p", 1
        for t in range(n):
            a = np.full((54, 96, 3), 30+40*t, np.uint8)
            frame = av.VideoFrame.from_ndarray(a, format="rgb24")
            frame.pts, frame.time_base = t, Fraction(1, fps)
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))


def lab_fixture(root, mode, steps):
    rel = f"{v.UNI}/{mode}_s0/8801"
    raw, media = root / "rollout" / rel, root / "media" / rel
    raw.mkdir(parents=True)
    media.mkdir(parents=True)
    (raw/"reset.json").write_bytes(plan.encoded(dict(scene=8801, choice="rough", **lab_state())))
    done = dict(task=v.UNI, mode=mode, scene=8801, seed=0, success=True, steps=steps, reason="success",
                choice="rough", goal="orange", checkpoint_sha256="a"*64, revision="fixture",
                hashes={"reset.json": plan.sha(raw/"reset.json")})
    (raw/"completed.json").write_bytes(plan.encoded(done))
    make_clip(media/"video.mp4", steps+1, 60)
    score = dict(**done, video_frames=steps+1, video_sha256=plan.sha(media/"video.mp4"),
                 completed_sha256=plan.sha(raw/"completed.json"))
    (media/"score.json").write_bytes(plan.encoded(score))
    return media


def test_end_to_end_held_frame_decode_and_exclusive_publication(run):
    av = pytest.importorskip("av")
    lab_fixture(run, "Full", 4)
    lab_fixture(run, "D", 2)
    out = run / "report"
    summary = v.build(run, out)
    assert summary["verified"] == 2 and summary["invalid"] == 0 and not summary["complete"]
    assert summary["decoded_single_frames"] == 8 and summary["decoded_comparison_frames"] == 10
    with (out/"videos.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[601]["decoded_frames"] == "3" and len(rows[601]["score_sha256"]) == 64
    jobs = json.loads((out/"comparisons.json").read_text())
    job, = [j for j in jobs if j["queue"] == "U1" and j["kind"] == "both_success"]
    assert job["held_frames"] == {"Full": 0, "D": 2}
    assert job["codec"] == "h264" and job["pts_errors"] == job["corrupt_frames"] == 0
    with av.open(str(out / job["video"])) as inp:
        stream = inp.streams.video[0]
        stream.thread_count = 1
        levels = []
        for i, f in enumerate(inp.decode(stream)):
            assert f.pts*f.time_base == Fraction(i, 60)
            rgb = f.to_ndarray(format="rgb24")
            levels.append([rgb[f.height//2, k*f.width//4].mean() for k in (1, 3)])
    np.testing.assert_allclose(levels, [[30, 30], [70, 70], [110, 110], [150, 110], [190, 110]], atol=6)
    for name, base in (("SHA256SUMS", out), ("inputs.sha256", run)):
        for line in (out/name).read_text().splitlines():
            digest, path = line.split("  ")
            assert plan.sha(base/path) == digest
    with pytest.raises(FileExistsError):
        v.build(run, out)


def test_pending_redirection_and_tampering_do_not_change_receipt(run):
    media = lab_fixture(run, "Full", 2)
    key = v.frozen_plan(run)[0][600]
    path = media / "score.json"
    score = json.loads(path.read_text())
    path.write_text("")
    row = v.inspect_episode(run, key)
    assert row["status"] == "pending" and row["success"] and row["missing"] == "score"
    for bad in (dict(success=False), dict(video_sha256="a"*64), dict(completed_sha256="a"*64)):
        path.write_bytes(plan.encoded(dict(score, **bad)))
        row = v.inspect_episode(run, key)
        assert row["status"] == "invalid" and row["success"] is True and row["decoded_frames"] == 3
    path.write_bytes(plan.encoded(score))
    (run / key_path(key) / "reset.json").write_text("{}")
    assert "reset SHA-256" in v.inspect_episode(run, key)["error"]


def key_path(key):
    return f'rollout/{key["task"]}/{key["mode"]}_s{key["seed"]}/{key["scene"]}'


def test_same_frame_count_at_wrong_clock_rejected(tmp_path):
    path = tmp_path / "wrong_clock.mp4"
    make_clip(path, 3, 20)
    stats = {"expected_frames": 3}
    with pytest.raises(ValueError, match="clock"):
        v.inspect_movie(path, 60, stats)
    assert stats["pts_errors"] == 2
    with pytest.raises(ValueError, match="frame count"):
        v.inspect_movie(path, 20, {"expected_frames": 4})


def test_tac_single_panel_score_supplies_both_states_and_binds_clip(run):
    key = v.frozen_plan(run)[0][0]
    raw = run / key_path(key)
    media = run / "media" / v.TM / "Full_s0" / "9000"
    raw.mkdir(parents=True)
    media.mkdir(parents=True)
    make_clip(media/"video.mp4", 3, 20)
    episode = dict(task=v.TM, mode="Full", group="T1", scene=9000, seed=0, success=False, steps=2,
                   reason="environment termination", checkpoint_sha256="b"*64, revision="fixture")
    done = dict(**episode, consumed=True, archive_complete=True, official_valid=True, frames=3, gaps=[])
    (raw/"completed.json").write_bytes(plan.encoded(done))
    receipt = plan.sha(raw/"completed.json")
    state = dict(joints=[0.]*9, velocity=[0.]*9, objects=[[0.]*13]*3,
                 destination=[0.]*13, robot_base=[0.]*13, ee=[0.]*7)
    panel = dict(mode="Full", seed=0, scene=9000, steps=2, receipt_sha256=receipt)
    score = dict(episode=episode, receipt_sha256=receipt, reset=state, initial=state, official_valid=True,
                 checks=dict(official_recheck_disagreements=dict(geometry=[])),
                 video=dict(panels=[panel], fps=20, decoded_frames=3, sha256=plan.sha(media/"video.mp4")))
    (media/"score.json").write_bytes(plan.encoded(score))
    row = v.inspect_episode(run, key)
    assert row["status"] == "verified" and row["state"] == dict(initial=state, reset=state)
    score["video"]["panels"].append(dict(panel, mode="D"))
    (media/"score.json").write_bytes(plan.encoded(score))
    assert v.inspect_episode(run, key)["status"] == "invalid"


def test_orphan_corrupt_mp4_is_indexed_but_never_selected(run):
    key = v.frozen_plan(run)[0][0]
    media = run / "media" / v.TM / "Full_s0" / "9000"
    media.mkdir(parents=True)
    (media/"video.mp4").write_bytes(b"truncated")
    pytest.importorskip("av")
    row = v.inspect_episode(run, key)
    assert row["status"] == "invalid" and "decode" in row["error"]
    assert row["decoded_frames"] == 0 and row["video_sha256"] == plan.sha(media/"video.mp4")


def test_cpu_jobs_preserve_order_selection_and_decoded_output(run):
    pytest.importorskip("av")
    lab_fixture(run, "Full", 4)
    lab_fixture(run, "D", 2)
    a, b = run / "serial", run / "cpu"
    serial = v.build(run, a)
    concurrent = v.build(run, b, workers=2)
    assert serial == concurrent
    for f in ("selection.json", "initial_states.json", "videos.csv", "comparisons.json"):
        assert (a / f).read_bytes() == (b / f).read_bytes()
    with pytest.raises(ValueError):
        v.build(run, run / "invalid", workers=0)
