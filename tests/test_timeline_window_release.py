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


def test_later_probes_can_only_annotate_an_existing_primary_vote():
    from timeline_window_release import contact_order, CONFIGS
    events = [dict(task="recog",split="train",episode="e",event_id=str(i),event_order=str(i),
                   slot=slot,cap="cap_smooth" if i < 3 else "cap_horizontal",
                   primary=str(int(i==1)),role="unprobed_alternatives",scene="s",policy="expert",
                   t="52",departure_type="withdraw") for i,slot in enumerate(["s1","s2","s0"],1)]
    inventory = [dict(task="recog",episode="e",has_rgb="1",has_touch="1")]
    folds = [dict(task="recog",config=c,episode="e",event_id="1",any_alternative="current",common="1",
                  verdict="assessable",recovered_cues="position_s0" if c!="R4" else "",
                  recovered_frames="22" if c!="R4" else "") for c in CONFIGS]
    row, = contact_order(events,folds,inventory)
    shortened, = contact_order(events[:2],folds,inventory)
    assert row["later_sustained_probe_at_l16_cue"]=="2"
    assert shortened["later_sustained_probe_at_l16_cue"]=="unobserved"
    assert shortened["l16_cues"]==row["l16_cues"]
    assert row["R4_sampled_recovered_frames"]==0
    with pytest.raises(ValueError,match="probe gap"):
        list(contact_order(events[::2],folds,inventory))
