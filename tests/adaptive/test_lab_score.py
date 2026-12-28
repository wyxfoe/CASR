"""Direct checks on stored measurements, eligibility and episode accounting."""
import json
import shutil

import numpy as np
import pytest

from adaptive_lab_score import batch, load, score, summarize, verify_episode
from test_lab_session import BoundaryRecords, FixtureClient, run_fixture


@pytest.fixture()
def episode(tmp_path):
    folder = tmp_path / "Full_s0" / "8801"
    run_fixture(folder, BoundaryRecords(), FixtureClient())
    return folder


def test_reconstruct_inputs_and_score(episode, tmp_path):
    row = verify_episode(episode)
    assert row["first_pad"] == "orange" and row["first_pad_state"] == 17
    assert row["strict_second"] and row["strict_all"] and row["joint"]
    assert row["all_mae_mrad"] == 0 and row["rewrite8_mrad"] == 0
    assert row["png_frames_per_stream"] == 18 and row["head_unique_png"] == 18
    report = batch(tmp_path, tmp_path / "report")
    assert report["verified"] == 1 and len(report["missing"]) == 59 and not report["complete"]
    assert report["groups"][0]["balanced_first"] is None
    assert len((tmp_path / "report/episodes.csv").read_text().splitlines()) == 2


def test_misses_and_wrong_then_right(episode):
    z = load(episode / "trajectory.npz")
    z["item"][5] = z["green"][0]
    z["item"][5, 2] += .015
    row, _ = score(z, "rough")
    assert row["wrong_then_success"] and row["first_pad_state"] == 5
    assert row["first_correct"] is False
    z["item"][5, 2] += .011
    z["item"][-1, 2] += .011
    z["success"][-1] = False
    row, dist = score(z, "rough")
    assert row["first_pad"] == "none" and row["first_pad_state"] is None
    assert not row["first_correct"] and not row["joint"]
    assert abs(dist[-1] - .011) < 1e-6
    assert abs(row["final_goal_mm"] - 11) < 1e-4


def test_second_rewrite_not_same_as_jump_or_tracking(episode):
    z = load(episode / "trajectory.npz")
    z["predicted"][0, 8, 0] += .051
    row, _ = score(z, "rough")
    assert row["rewrite8_mrad"] == pytest.approx(51)
    assert row["jump8_mrad"] == pytest.approx(1)
    assert row["all_mae_mrad"] == 0 and row["first_alarm_t"] == 8
    assert not row["strict_second"] and not row["strict_all"]


def test_short_episode_ineligible(episode):
    z = load(episode / "trajectory.npz")
    for k in ("item", "q", "ee", "orange", "green", "success"):
        z[k] = z[k][:9]
    z["target"] = z["target"][:8]
    z["predicted"] = z["predicted"][:1]
    row, _ = score(z, "rough")
    assert row["strict_all"] is row["strict_second"] is row["rewrite8_mrad"] is None
    assert row["jump8_mrad"] is row["block2_mae_mrad"] is None


def test_balance_and_eligibility(episode):
    base = verify_episode(episode)
    rows = [dict(base, scene=8800+i, choice="rough" if i < 3 else "plain",
                 success=i >= 2, first_correct=i >= 2) for i in range(5)]
    rows[0].update(strict_second=None, strict_all=None, joint=None)
    result = summarize(rows)
    assert result["success"] == 3 and result["balanced_first"] == pytest.approx(2/3)
    assert result["rough_success"] == 1 and result["plain_success"] == 2
    assert result["strict_all_eligible"] == 4
    with pytest.raises(ValueError, match="duplicated"):
        summarize(rows + [rows[0]])


def test_rejects_receipt_tampering(episode):
    path = episode / "completed.json"
    data = json.loads(path.read_text())
    data["success"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_episode(episode)


def test_rejects_lossless_archive_damage(episode):
    with (episode / "rgb.zip").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_episode(episode)


@pytest.mark.skipif(not all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe")),
                    reason="CPU video tools unavailable")
def test_video_decodes_all_boundaries(episode, tmp_path):
    video = tmp_path / "proof.mp4"
    result = verify_episode(episode, video)
    assert video.is_file() and result["video_frames"] == 18 and len(result["video_sha256"]) == 64


@pytest.mark.skipif(not all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe")),
                    reason="CPU video tools unavailable")
def test_synchronized_comparison_and_paired_noise(episode, tmp_path):
    from adaptive_lab_compare import pair, render, pane

    second = tmp_path / "D_s0" / "8801"
    run_fixture(second, BoundaryRecords(), FixtureClient(), mode="D")
    path = tmp_path / "comparison.mp4"
    result = render(tmp_path, 0, 8801, ["Full", "D"], path)
    assert result["video"]["decoded"] == 18
    assert result["pairs"][0]["matched_draws"] == 3
    assert result["pairs"][0]["item_mm"] == 0
    assert pane(None, result["sources"]["Full"], 18).shape == (316, 800, 3)
    x, y = (load(d / "trajectory.npz") for d in (episode, second))
    y["noise"][1, 0, 0] += .001
    with pytest.raises(AssertionError):
        pair("Full", "D", x, y)


@pytest.mark.skipif(not all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe")),
                    reason="CPU video tools unavailable")
def test_native_movie_clock_is_separate(tmp_path):
    from adaptive_lab_score import native_video
    from casr_movie import Movie

    dest = tmp_path / "native/video"
    dest.mkdir(parents=True)
    with Movie(dest / "8801_failed.mp4", fps=10, threads=1) as movie:
        for i in range(5):
            movie.frame(np.full((64, 96, 3), 32*i, dtype="u1"))
    assert native_video(tmp_path, 8801, False, 5) == dict(native_frames=5, native_playback_fps=10)
    with pytest.raises(ValueError, match="clock"):
        native_video(tmp_path, 8801, False, 6)


def test_full_timeout_preserves_last_four_commands(tmp_path):
    folder = tmp_path / "NF_s0" / "8801"
    client = FixtureClient()
    done = run_fixture(folder, BoundaryRecords(success_at=None), client, mode="NF")
    assert not done["success"] and done["reason"] == "step_limit" and done["steps"] == 300
    assert client.calls == list(range(0, 300, 8)) and done["replans"] == 38
    z = load(folder / "trajectory.npz")
    np.testing.assert_array_equal(z["target"][-4:], z["predicted"][-1, :4])
    np.testing.assert_array_equal(z["physical"][[0, -1]], [240, 840])
    assert z["length"][-1] == 31
    row = verify_episode(folder)
    assert row["first_pad"] == "none" and row["strict_all"] and not row["joint"]
    assert row["png_frames_per_stream"] == 301
