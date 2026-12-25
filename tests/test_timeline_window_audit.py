"""No CUDA, deployments or payloads are needed to check the decision and receipt contracts."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from timeline_window_score import (classify, characterize, compare_sets, group, mixing, select_row,
                                   stage, union)
from timeline_window_runner import planned, publish, checked
from timeline_window_perf import check_keys, matrix, telemetry, stats
from timeline_window_protocol import sha


def signals(a,b):
    return {(cue,t):(v,v) for cue, seq in (("s0",a),("s2",b)) for t,v in enumerate(seq)}


@pytest.mark.parametrize("a,b,expected", [(0,0,0),(1,0,1),(-1,1,1),(-1,0,-1),(-1,-1,-1)])
def test_union(a,b,expected):
    assert union((a,b)) == expected


def test_cue_identity_unknown_and_any_alternative():
    r=classify([0,1,2,3], signals([1,0,0,0], [1]*4), ["s0","s2"], 12, 5, 0)
    assert r["outcome"] == r["strict"] == "new"
    assert r["recovered_frames"] == "0" and r["recovered_cues"] == "s0"
    assert r["any_alternative"] == "current"
    assert r["prior_groups"]=="E" and r["post_groups"]=="L" and r["coincidence"]=="separate"
    assert characterize({"a":0,"b":1},{"a":-1,"b":1})=="unknown"
    assert characterize({"a":-1},{"a":1})=="unknown"
    assert characterize({"a":0,"b":1},{"a":0,"b":1})=="miss"
    assert characterize({"a":1},{"a":-1})=="current"


def test_same_tick_can_inform_request_but_is_not_precontact():
    x=classify([0,1,2,3],signals([0,0,1,0],[0]*4),["s0"],10,5,0)
    assert x["outcome"]=="new" and x["strict"]=="miss" and x["post2"]
    y=classify([0,0,0,0],signals([1],[1]),["s0"],0,5,0)
    assert y["outcome"]=="current" and not y["sampled"]=="1" and y["post_frames"]==1


def test_groups_can_mix_and_skip():
    assert group([2,4,6,8],{2,8})=="EL"
    assert mixing("E","L")=="separate"
    assert mixing("-","E")=="missing"
    assert mixing("E","E")=="within"
    assert mixing("EL","L")=="both"


def test_first_match_fixed_by_timing():
    base=dict(tactile_reliable="1",t="48",adjustable="1",primary_cues="position_s0")
    assert stage("recog",base,"")=="assessable"
    assert stage("recog",dict(base,t=""),"")=="unknown_signal"
    assert stage("recog",dict(base,adjustable="0"),"")=="late"
    assert stage("fr3",dict(reason="qualified",qualified="1"),"unknown")=="unknown_role"
    assert stage("fr3",dict(reason="no_confirmed_bilateral_change"),"")=="no_fresh_signal"


def test_no_posthoc_ranking():
    def trial(name,net=4,r=0,k=0):
        return dict(config=name,net=net,lost_recent=r,lost_post2=k,nominal_span_ms=1500)
    assert min([trial("D32"),trial("L16"),trial("L4",k=1)],key=select_row)["config"]=="L16"
    assert min([trial("L4",net=2),trial("D32",net=4)],key=select_row)["config"]=="D32"
    assert min([trial("L16"),trial("L4")],key=select_row)["config"]=="L4"


def test_extra_stride_uncertainty_cannot_drop_core_events():
    base=dict(task="recog",level="primary",split="train",primary=1,episode="ep",event_id="ep/a",t=48,
              stage="assessable",scene=1,strict="new",any_alternative="current",raw_outcome="new",
              before_frames=2,post2=1,recent="11",after_cues="01",continuous="new",pad=0,unique=4,
              shared_previous=0,groups="within",view_rescue=0,views_sufficient=0,span_ms=300)
    studies={"R4":"miss","L4":"new","L16":"new","D32":"new","R4d6":"unknown"}
    sample=[dict(base, config=c,outcome=m) for c,m in studies.items()]
    spec={c:dict(T=4,d=2,offsets=[-6,-4,-2,0]) for c in studies}
    panel, report=compare_sets(sample,spec)
    assert [p["common"] for p in panel]==[1,1,1,1,0]
    assert [p["gained"] for p in report]==[0,1,1,1,0]
    panel,_=compare_sets(sample,spec,True)
    assert all(not p["common"] for p in panel)
    with pytest.raises(ValueError,match="duplicate"):
        compare_sets(sample+sample[:1],spec)
    with pytest.raises(ValueError,match="unmatched"):
        compare_sets(sample[:-1],spec)


def test_exclusive_launch_immutable_receipts_and_error_on_bad_sha(tmp_path):
    f=tmp_path/"claim.json"
    publish(f, {"owner":0})
    with pytest.raises(FileExistsError):
        publish(f,{"owner":1})
    assert '"owner": 0' in f.read_text()
    hashes = {}
    for name in ("shape_checks.json","perf_env.json"):
        path = tmp_path/name
        publish(path,{"stage":"check"})
        hashes[name] = sha(path)
    publish(tmp_path/"complete.json",dict(sha256=hashes))
    (tmp_path/"perf_env.json").write_text("corrupt")
    with pytest.raises(ValueError,match="hash"):
        checked(tmp_path,"R4",0,0,1,"id","0"*40)


def test_incomplete_process_and_duplicated_sequence_rejected():
    assert list(planned()) == matrix()
    for size in (20,40):
        seq=[(c,r,i) for c,r,p in planned() for i in range(size)]
        check_keys(seq,size)
        for bad in (seq[:-1],seq[:-1]+seq[:1],seq[:-1]+[("D32",5,0)]):
            with pytest.raises(ValueError):
                check_keys(bad,size)


def test_telemetry_during_plan_does_not_allow_foreign_work():
    job=dict(pid=20,worker_start="2026-12-25T10:00:00",worker_end="2026-12-25T10:00:01")
    sample=dict(utc="2026-12-25T10:00:00.250",compute=[20,21],graphics=[])
    with pytest.raises(ValueError,match="exclusive"):
        telemetry(dict(samples=[sample]),job,"worker",{})
    with pytest.raises(ValueError,match="exclusive"):
        telemetry(dict(samples=[]),job,"worker",{})


def test_keep_tail_and_reject_infinite():
    z=stats([1]*99+[900])
    assert z["maximum"] == 900 and z["mean"]==9.99
    with pytest.raises(ValueError):
        stats([float("nan")])
