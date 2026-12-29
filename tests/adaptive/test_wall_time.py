"""Allocation arithmetic only. Synthetic nested wall-clock readings in seconds."""
import numpy as np
import pytest

from adaptive_wall_time import compile_costs, gpu_usage, split


def example(m="Full",requests=10,wall=12):
    return dict(queue="T2", task="recog07", scene="9100", mode=m, seed="0",
                receipt_sha256="a"*64, steps=4*requests, requests=requests,
                wall_s=wall, control_s=wall-2, roundtrip_s=2, worker_s=1.3)


def test_nested_clocks_and_weighting():
    a = example()
    b = example("V",requests=5,wall=8)
    np.testing.assert_allclose(split(a),[1.3,.7,8,2])
    data = compile_costs([a,b],[a,b])
    r = next(row for row in data if row["mode"]=="all")
    assert r["seconds"] == 20 and r["simulated_control_s"]==3
    assert r["roundtrip_ms"] == pytest.approx(4000/15)
    assert r["worker_pct"] == pytest.approx(13)
    assert r["control_other_pct"] == pytest.approx(60)
    assert sum(v for k,v in r.items() if k.endswith("_pct")) == pytest.approx(100)


@pytest.mark.parametrize("key,value", [
    ("worker_s",-1),("roundtrip_s",1.29),("control_s",13),("wall_s",np.nan),
    ("wall_s",np.inf),("mode","D"),("receipt_sha256","b"*64),("steps",44),("requests",11)])
def test_reject_invalid_duration_or_key(key, value):
    with pytest.raises(ValueError):
        compile_costs([example()],[{**example(),key:value}])


def test_reject_incomplete_or_duplicated_cost():
    with pytest.raises(ValueError,match="missing"):
        compile_costs([example()],[])
    with pytest.raises(ValueError,match="linkage"):
        compile_costs([example(),example()],[example(),example()])


def test_gpu_leases_count_once_and_preserve_failed_resources():
    def lease(card, start, end, utilization, rc="0"):
        return dict(status="exit", gpu_class="H200", role="cache", device_alias=card,
                    seconds=end-start, exit_code=rc, start_epoch=start, end_epoch=end,
                    mean_util_percent=utilization)

    jobs = [lease("a",0,20,10),lease("a",20,60,40),lease("b",10,30,"","1"),dict(gpu_class="CPU")]
    r, = gpu_usage(jobs)
    assert r["devices"] == r["max_concurrent"] == r["leases_with_samples"] == 2
    assert r["weighted_gpu_util_pct"] == 30 and r["gpu_hours"] == pytest.approx(80/3600)
    assert r["failed"] == 1
    jobs[0]["status"] = "running"
    with pytest.raises(ValueError,match="unsealed"):
        gpu_usage(jobs)
