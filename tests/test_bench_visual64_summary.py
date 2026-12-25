"""Synthetic arithmetic and receipt checks. None of these rows enters the research tables."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import bench_visual64_summary as s


def jobs():
    start = datetime(2026,12,25,tzinfo=timezone.utc)
    data = []
    for r in range(1,5):
        for pos,cfg in enumerate(sorted(s.CONFIGS,key=lambda c:s.schedule(r,c)),1):
            j = dict(config=cfg,round=r,position=pos,attempt=1)
            for stamp in ("start","worker_start","worker_end","stages_start","stages_end","end"):
                j[stamp] = start.isoformat()
                start += timedelta(seconds=1)
            data.append(j)
    return data


def test_missing_duplicate_and_overlap():
    source = jobs()
    assert s.ordered_jobs(source) == []
    assert s.ordered_jobs(source[:-1]) == [("L16",4)]
    with pytest.raises(ValueError,match="duplicate"):
        s.ordered_jobs(source+[source[0]])
    overlapping = deepcopy(source)
    overlapping[1]["start"] = source[0]["worker_end"]
    with pytest.raises(ValueError,match="overlap"):
        s.ordered_jobs(overlapping)
    wrong = deepcopy(source)
    wrong[0]["position"] = 4
    with pytest.raises(ValueError,match="position"):
        s.ordered_jobs(wrong)


def test_keep_long_tail_and_strict_overrun():
    times = [100.,150.,199.,200.,801.]
    a = s.describe_times([dict(worker_ms=v) for v in times], [])
    assert a["worker_maximum_ms"] == 801 and a["worker_mean_ms"] == 290
    assert a["over_200_n"] == 1 and a["over_200_fraction"] == .2
    assert a["worker_p50_ms"] == 199 and a["worker_p95_ms"] == pytest.approx(680.8)
    assert a["slack_to_p95_ms"] == pytest.approx(-480.8)
    assert a["encoder_mean_ms"] is None
    empty = s.describe_times([],[])
    assert empty["worker_n"] == 0 and empty["worker_p95_ms"] is None and empty["over_200_n"] is None


def test_paired_deltas_align_keys_without_pooling_rounds():
    data = []
    for cfg in s.CONFIGS:
        for r in (1,2):
            for repeat in (1,2):
                for i in range(20):
                    data.append(dict(config=cfg, round=r, repeat=repeat, index=i, episode="e", t=i, noise_sha256="x",
                                     worker_ms=5*i+r+repeat+list(s.CONFIGS).index(cfg)))
    details, pairs = s.pair_differences(data[::-1], [])
    assert len(details) == 6*80
    assert all(d["delta_ms"] == 3 for d in details if d["base"]=="R4" and d["candidate"]=="D32")
    assert pairs[0]["n"] == 80 and pairs[0]["mean"] == 1
    with pytest.raises(ValueError,match="duplicate pair key"):
        s.pair_differences(data+[data[0]],[])
    data[-1]["noise_sha256"] = "changed"
    _, partial = s.pair_differences(data,[])
    assert partial[2]["n"] == 79


def test_order_no_omissions_or_noise_drift():
    first = dict(run_id="bench", round=1, attempt=1, config="R4", position=1)
    job = dict(first, worker=40, stages=20)
    inputs = {("train","R4",i):dict(episode="e",t=str(i),noise_sha256=str(i)) for i in range(20)}
    data = [dict(**first,sequence=i,index=i%20,repeat=i//20+1,worker_ms=100,
                 **inputs["train","R4",i%20]) for i in range(40)]
    data = [{k:str(v) for k,v in r.items()} for r in data]
    s.check_sequences(data,job,"worker",inputs)
    with pytest.raises(ValueError,match="incomplete"):
        s.check_sequences(data[:-1],job,"worker",inputs)
    with pytest.raises(ValueError,match="sequence"):
        s.check_sequences(data[::-1],job,"worker",inputs)
    data[30]["noise_sha256"] = "wrong"
    with pytest.raises(ValueError,match="sequence"):
        s.check_sequences(data,job,"worker",inputs)
    data[30]["noise_sha256"] = "10"
    data[30]["worker_ms"] = "nan"
    with pytest.raises(ValueError,match="duration"):
        s.check_sequences(data,job,"worker",inputs)


def test_peak_is_a_batch_statistic(tmp_path):
    meta = dict(jobs()[0], model_load_ms=100.)
    scope = dict(resident=dict(allocated=100,reserved=150),peak=dict(allocated=130,reserved=190),
                 increase=dict(allocated=30,reserved=40))
    memory = dict(units="bytes", warm_ms=np.arange(1.,11.).tolist(),cold_ms=101.,worker=scope,stages=scope)
    s.dump(tmp_path/"correct",memory)
    m = s.memory_row(tmp_path/"correct",meta)
    assert m["worker_increase_reserved_bytes"] == 40
    assert m["stages_peak_allocated_bytes"] == 130
    scope["increase"]["reserved"] = 1
    s.dump(tmp_path/"incorrect",memory)
    with pytest.raises(ValueError,match="allocator"):
        s.memory_row(tmp_path/"incorrect",meta)


def test_telemetry_rejects_unoccupied_or_foreign_samples():
    from bench_visual64_telemetry import check_activity
    idle = dict(compute=[],graphics=[])
    own = dict(compute=[17],graphics=[])
    assert check_activity([idle,own],17) == 2
    for bad in (idle,dict(compute=[17,18],graphics=[]),dict(compute=[17],graphics=[18])):
        with pytest.raises(ValueError,match="foreign"):
            check_activity([own,bad],17,active=True)
    with pytest.raises(ValueError,match="gap"):
        check_activity([],17)


def test_redaction_blocks_private_fields(tmp_path):
    from bench_visual64_telemetry import check_redaction
    d = tmp_path/"receipts/lease01"
    d.mkdir(parents=True)
    s.dump(d/"lease.json",dict(device=dict(host="demo.private.example", gpu="fake-device-id")))
    public = tmp_path/"public"
    public.mkdir()
    s.dump(public/"example.json",dict(device="NVIDIA H200"))
    check_redaction(tmp_path,public)
    for x in ('"pid"', "demo.private.example", "fake-device-id", "/data/wyx/x"):
        (public/"note.md").write_text(x)
        with pytest.raises(ValueError,match="private"):
            check_redaction(tmp_path,public)
