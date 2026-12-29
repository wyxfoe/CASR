"""Public counts must not confuse missing cases, a tie and an observed failure."""
import gzip
import hashlib
from importlib import import_module
import json
from pathlib import Path

import pytest


@pytest.fixture
def pub(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return import_module("adaptive_publication")


def test_counts_and_empty_bounds(pub):
    assert pub.fraction(dict(x_num="0",x_den="0"),"x")=="N/A"
    assert pub.fraction(dict(x_num="0",x_den="2"),"x",True)=="0/2 (0.0%)"
    assert pub.ci(dict(ci95_low_pp="0",ci95_high_pp="0"))=="[0.0, 0.0]"
    assert pub.ci(dict(ci95_low_pp="",ci95_high_pp=""))=="N/A"
    assert pub.wtl(dict(pairs="0"))=="N/A"
    with pytest.raises(ValueError):
        pub.fraction(dict(x_num="4",x_den="3"),"x")
    assert pub.pct("0")=="0.0%" and pub.pct("")=="N/A"


def test_paper_escapes_and_keys(pub):
    code=pub.tex_table("Header","x",["A","95% CI"],[["1/3","33.3%"]],"Note")
    for token in (r"\toprule",r"\midrule",r"\bottomrule",r"95\% CI",r"33.3\%"):
        assert code.count(token)==1
    assert r"\\%" not in code
    with pytest.raises(ValueError):
        pub.tex_table("Header","x",["A","B"],[["1/3"]],"Note")
    with pytest.raises(ValueError):
        pub.indexed([{"k":1},{"k":1}],"k")


def test_stage_failure_counts_are_disjoint(pub):
    no_lift = dict(success="False", correct_lift="0", target_lift_i="", geometry_i="",
                   released_i="", stable_i="", steps="552")
    lifted = dict(no_lift, correct_lift="1", target_lift_i="352")
    inside = dict(lifted, geometry_i="435", target_lift_i="252")
    released = dict(lifted, geometry_i="475", released_i="481", target_lift_i="452")
    success = dict(released, stable_i="492", success="True", steps="492")
    assert pub.failure_counts([success]) == [0, 0, 0, 0, 0, "N/A"]
    assert pub.failure_counts([no_lift, lifted, inside, released, success]) == [4, 1, 1, 1, 1, "10.00"]
    for row in (dict(inside, released_i="430"), dict(no_lift, correct_lift="1"),
                dict(lifted, target_lift_i="553"), dict(released, stable_i="552")):
        with pytest.raises(ValueError):
            pub.failure_counts([row])


def test_video_links_follow_compression(pub):
    p = pub.Packet.__new__(pub.Packet)
    p.files = {"a.csv": {}, "b.csv.gz": {}}
    assert pub.packet_link(p, "a.csv") == "[a.csv](data/a.csv)"
    assert pub.packet_link(p, "b.csv") == "[b.csv.gz](data/b.csv.gz)"
    with pytest.raises(ValueError):
        pub.packet_link(p, "missing.csv")


def test_first_turn_can_be_a_revisit_and_no_following_request_is_missing(pub):
    episode = dict(queue="T1", mode="Full", seed="1", scene="9003")
    first = dict(episode, next_motion_request_t="36", event="2", rejection="1", reexploration="0")
    later = dict(first, next_motion_request_t="68", event="3", reexploration="1")
    gate = dict(queue="U1", mode="Full", gate="gh", event="first_arrival", episodes="1",
                missing_event="0", no_prior="0", no_follow="1", paired="0", median_delta="", median_abs_delta="")
    packet = pub.Packet.__new__(pub.Packet)
    packet.files = {"event_gate_summary.csv":{}, "event_gate_pairs.csv.gz":{}}
    packet.e = {("T1", "Full", "1", "9003"): dict(first_next_motion_request_t="36")}
    packet.rows = {"contacts":[later,first], "online_gate_axes":[], "event_gate_summary":[gate]}.__getitem__
    out = "\n".join(pub.gate_tables(packet))
    assert "| T1 | 1 | 0 | 1 |" in out
    assert "| U1 | 历史 | 首次到垫 | 0 | 0 | 1 | 0 | N/A | N/A |" in out
    gate["paired"] = "1"
    with pytest.raises(ValueError, match="denominator"):
        pub.gate_tables(packet)
    first["next_motion_request_t"] = "40"
    with pytest.raises(ValueError, match="clock"):
        pub.gate_tables(packet)


def test_digest_before_reporting(tmp_path,pub):
    h=lambda b:hashlib.sha256(b).hexdigest()
    data=b"mode,n\nV,4\n"
    contents=gzip.compress(data,mtime=0)
    blob=tmp_path/"rates.csv.gz"
    blob.write_bytes(contents)
    meta={"sealed":False,"files":{blob.name:{"original_sha256":h(data),"sha256":h(contents)}}}
    path=tmp_path/"packet.json"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="unsealed"):
        pub.Packet(tmp_path)
    archive=pub.Packet.__new__(pub.Packet)
    archive.files=meta['files']
    archive.path=tmp_path
    assert archive.rows("rates")==[{"mode":"V","n":"4"}]
    blob.write_bytes(b"edited")
    with pytest.raises(ValueError,match="tampered"):
        pub.Packet(tmp_path,True)
