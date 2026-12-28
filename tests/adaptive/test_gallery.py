"""Offline gallery fixtures use the producer's metadata functions, never its renderer."""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

import pytest

import adaptive_gallery as gallery
import adaptive_videos as videos


@pytest.fixture
def directory(tmp_path):
    run = tmp_path / "development"
    folder = run / "analysis" / "录像 #1"
    folder.mkdir(parents=True)
    rows = []

    def episode(q, scene, mode, success, status="verified"):
        task = videos.SCENES[q][0]
        video = f"media/{task}/{mode}_s0/{scene}/video.mp4"
        path = run / video
        path.parent.mkdir(parents=True)
        path.write_bytes(b"movie bytes must stay external")
        row = dict(queue=q, scene=scene, task=task, mode=mode, seed=0, order=len(rows),
                   status=status, video=video, steps=3, success=success, fps=videos.FPS[task],
                   decoded_frames=4, duration_s=4/videos.FPS[task])
        rows.append(row)
        return row

    episode("T1", 9000, "Full", False)["reason"] = "</script><script>bad()</script>"
    episode("T1", 9000, "D", True)
    episode("T2", 9100, "DPX", None, "invalid")["error"] = "decode"
    episode("T2", 9100, "Full", None, "pending")
    episode("T2", 9101, "DPX", False, "pending")["missing"] = "score, video"
    episode("T2", 9101, "Full", True)
    episode("T2", 9102, "Full", True)
    episode("T2", 9102, "DPX", False)
    for mode, success in [("Full", False), ("D", True)]:
        row = episode("U1", 8801, mode, success)
        row.update(choice="rough", goal="orange")
        initial = {k: [0.]*7 for k in ("item", "ee", "orange", "green")}
        row["state"] = dict(initial=dict(q=[0.001 * success]+[0.]*8, **initial))

    selection = videos.select_pairs(rows)
    jobs = list(videos.comparisons(rows, selection))
    for job in jobs:
        job["modes"] = [rows[i]["mode"] for i in job.get("orders", [])]
        if job["status"] == "ready":
            name = f'{job["queue"]}_{job["kind"]}.mp4'
            (folder / name).write_bytes(b"comparison bytes must stay external")
            job.update(video=name, status="rendered", fps="20", decoded_frames=4, duration_s=.2)
    states = {r["order"]: r.pop("state") for r in rows if "state" in r}
    for name, data in (("selection", selection), ("initial_states", states),
                       ("comparisons", jobs), ("summary", {"run_id": run.name})):
        (folder / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")
    with (folder / "videos.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=videos.COLUMNS)
        writer.writeheader()
        writer.writerows(reversed(rows))
    return folder


@pytest.mark.parametrize("location", ["inside", "sibling", "outside"])
def test_cli_offline_relative_urls_and_escaped_metadata(directory, tmp_path, location):
    dest = {"inside": directory, "sibling": directory.parent, "outside": tmp_path / "elsewhere"}[location]
    out = dest / "gallery.html"
    subprocess.run([sys.executable, str(Path(gallery.__file__).resolve()),
                    "--videos", str(directory), "--out", str(out)], check=True)
    page = out.read_text(encoding="utf-8")
    assert page.count("<video ") == 1 and "controls" in page
    assert all(token not in page for token in ("<img", "base64,", "bytes must stay external",
                                               str(tmp_path), "fetch(", "<script>bad()", "<script src"))
    assert "default-src 'none'" in page and 'lang="zh-CN"' in page
    data = json.loads(re.search(r'id="snapshot">(.*?)</script>', page, re.S)[1])
    assert data["singles"][0]["reason"] == "</script><script>bad()</script>"
    assert [r["order"] for r in data["singles"]] == list(range(10))
    assert set(data["names"]) == set(videos.TASKS[videos.TM])
    assert data["names"]["DPX"] == "Direct Plus"
    assert data["names"]["Full"] == "Independent Dynamic"
    links = [r["src"] for r in data["jobs"] + data["singles"] if r["src"]]
    assert len(links) == 10  # Seven single episodes and three comparisons.
    for href in links + list(data["links"].values()):
        assert not href.startswith("/") and ":" not in href and "#" not in href
        assert (dest / unquote(href)).is_file()
    with pytest.raises(FileExistsError):
        gallery.build(directory, out)
    assert out.read_text(encoding="utf-8") == page


def test_nested_seal_and_explicit_outside_rebuild(directory, tmp_path):
    run = directory.parent.parent
    nested = directory.parent / "seal_1" / "videos"
    nested.parent.mkdir()
    directory.rename(nested)
    out = nested / "gallery.html"
    for base in (None, run):
        rows = gallery.snapshot(nested, out, base)["singles"]
        assert rows[0]["src"] == "../../../media/recog07/Full_s0/9000/video.mp4"
        assert (nested / rows[0]["src"]).is_file()
    outside = tmp_path / "separate"
    nested.rename(outside)
    out = outside / "gallery.html"
    assert gallery.snapshot(outside, out, run)["singles"][0]["src"].startswith("../development/media/")
    with pytest.raises(ValueError, match="wrong campaign"):
        gallery.snapshot(outside, out, tmp_path)
    (outside / "summary.json").write_text(json.dumps(dict(run_id=run.name, complete=True, verified=10)))
    with pytest.raises(ValueError, match="unresolved"):
        gallery.snapshot(outside, out, run)


def test_first_case_stays_selected_with_missing_video_and_distinct_initial_states(directory):
    data = gallery.snapshot(directory, directory / "gallery.html")
    singles = data["singles"]
    assert [r["success"] for r in singles[:5]] == [False, True, None, None, False]
    assert singles[2]["error"] == "decode" and singles[4]["missing"] == "score, video"
    assert all(r["src"] is None for r in singles[2:5])  # Files since added are still unverified.
    assert singles[0]["src"] == "../../media/recog07/Full_s0/9000/video.mp4"
    jobs = {(j["queue"], j["kind"]): j for j in data["jobs"] if j["kind"] != "fixed"}
    assert len(jobs) == 8
    win = jobs["T2", "win"]
    assert win["orders"] == [5, 4] and win["missing_modes"] == ["DPX"]
    assert win["provisional"] and win["strict_pair"] is None and win["src"] is None
    assert data["groups"]["T2"]["counts"]["win"] == 2
    assert jobs["T2", "loss"]["status"] == "pending"
    assert jobs["U1", "win"]["status"] == "absent"
    loss = jobs["U1", "loss"]
    assert loss["strict_pair"] is False and loss["src"] == "U1_loss.mp4"
    assert loss["delta"]["initial"]["arm_max_mrad"] == 1
    assert singles[9]["state"]["initial"]["q"][0] == .001
    fixed = data["jobs"][0]
    assert fixed["modes"] == ["Full", "D"] and "DPX" in fixed["missing_modes"]


def test_missing_or_unsafe_video_never_becomes_a_link(directory):
    out = directory / "gallery.html"
    (directory / "U1_loss.mp4").unlink()
    data = gallery.snapshot(directory, out)
    job, = [j for j in data["jobs"] if j["kind"] == "loss" and j["queue"] == "U1"]
    assert job["src"] is None and job["status"] == "rendered" and job["orders"] == [8, 9]
    path = directory / "T1_fixed.mp4"
    (directory / "alias.mp4").symlink_to(path)
    for unsafe in (str(path), "https://example.invalid/movie.mp4", "//host/movie.mp4",
                   "alias.mp4", "../" + directory.name + "/" + path.name, "videos.csv"):
        assert gallery.source(directory, dict(video=unsafe, status="verified"), out) is None
    with pytest.raises(ValueError, match="HTML"):
        gallery.build(directory, path)
    assert path.read_bytes() == b"comparison bytes must stay external"


def test_mixed_snapshot_never_relabels_a_case(directory):
    path = directory / "selection.json"
    selection = json.loads(path.read_text())
    selection["T2"]["first"]["win"] = 2
    path.write_text(json.dumps(selection))
    out = directory / "gallery.html"
    with pytest.raises(ValueError, match="selection mismatch"):
        gallery.build(directory, out)
    assert not out.exists()


def test_missing_state_index_does_not_invent_states_or_change_receipts(directory):
    (directory / "initial_states.json").unlink()
    data = gallery.snapshot(directory, directory / "gallery.html")
    assert "initial_states.json" not in data["links"]
    assert all(r["state"] is None for r in data["singles"])
    assert data["singles"][9]["success"] is True
    assert data["groups"]["U1"]["counts"]["loss"] == 1


def test_unselected_pair_cannot_point_to_another_clip(directory):
    path = directory / "comparisons.json"
    jobs = json.loads(path.read_text())
    unselected = next(j for j in jobs if j["queue"] == "U1" and j["kind"] == "win")
    unselected.update(status="rendered", video="U1_loss.mp4")
    path.write_text(json.dumps(jobs))
    with pytest.raises(ValueError, match="unselected"):
        gallery.snapshot(directory, directory / "gallery.html")
