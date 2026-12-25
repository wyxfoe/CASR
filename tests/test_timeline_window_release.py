"""Lossless public replay, uncertainty and privacy guards. No raw data is needed."""
import gzip
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from timeline_window_protocol import table
from timeline_window_release import condensed, intervals, verify_export_files


def clip(frame, camera="a", decision="1"):
    return dict(split="val", episode="e", event_id="a1", frame=frame, view=camera, cue="object",
                visible=decision, raw_visible="1", reason="measured", source_s=frame*.05)


def test_frame_runs_respect_timestamps_independent_views_and_unknowns(tmp_path):
    p = tmp_path/"main.csv"
    table(p, (clip(t,v) for t in [0,1,2,3,6] for v in ("a","b")))
    fixes = {("recog","e",1,"b","object","visible")}
    out = sorted(intervals(p,"recog","main",fixes), key=lambda r:(r["view"], r["start"]))
    assert [(r["start"],r["stop"],r["visible"]) for r in out] == [
        (0,4,"1"),(6,7,"1"),(0,1,"1"),(1,2,"?"),(2,4,"1"),(6,7,"1")]
    assert all(r["raw_visible"] == r["team_visible"] == "1" for r in out)
    assert sum(r["stop"]-r["start"] for r in out)==10


@pytest.mark.parametrize("frames", [(1,1),(2,1)])
def test_refuse_colliding_or_reversed_labels(tmp_path,frames):
    table(tmp_path/"main.csv", [clip(i) for i in frames])
    with pytest.raises(ValueError,match="unordered"):
        list(intervals(tmp_path/"main.csv","recog","main",set()))


def test_condensed_clocks_preserve_float_text_and_never_replace(tmp_path):
    p = tmp_path/"clock.csv"
    table(p,[dict(frame="3",time="1795161584.8478603",unused="dummy")])
    for name in ["a","b"]:
        condensed(p,tmp_path/f"{name}.csv.gz",["frame","time"])
    a = (tmp_path/"a.csv.gz").read_bytes()
    assert a == (tmp_path/"b.csv.gz").read_bytes()
    assert gzip.decompress(a)==b"frame,time\n3,1795161584.8478603\n"
    with pytest.raises(FileExistsError):
        condensed(p,tmp_path/"a.csv.gz",["frame"])


def test_seal_detects_changed_files_and_refuses_private_locations(tmp_path):
    p = tmp_path/"notice.md"
    p.write_text("approved")
    a = verify_export_files(tmp_path)
    p.write_text("changed")
    assert a != verify_export_files(tmp_path)
    p.write_text("/home/example/private")
    with pytest.raises(ValueError,match="private"):
        verify_export_files(tmp_path)
