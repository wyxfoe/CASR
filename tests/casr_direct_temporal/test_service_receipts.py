"""Parser unit tests only. These short log fragments never enter the episode ledger."""
import json

import pytest

from scripts.casr_direct_temporal.service_check import parse, summary


def lines():
    data = dict(task="recog07", mode="D_CUR", seed=0, scene=9000,
                checkpoint_sha256="1"*64, revision="9"*40, ablation_id="D_CUR",
                parent_mode="D", visual_sampling="current", spatial_rule="intact", bank_sha256="8"*64)
    return ["SELECT "+json.dumps(data),
            "PLAN 0 1.234 9.000 1 "+"a"*64, "PLAN 4 1.345 4.567 1 "+"b"*64]


def test_service_call_boundaries(tmp_path):
    p = tmp_path/"parser.txt"
    p.write_text("\n".join(lines()+lines()))
    records = parse(p)
    assert len(records) == 2
    assert records[0][1] == [(0, 1.234, 1, "a"*64), (4, 1.345, 1, "b"*64)]
    assert records[0] == records[1]


@pytest.mark.parametrize("bad,reason", [
    (["SELECT {}"], "incomplete service identity"),
    (lines()[1:], "out-of-order call"),
    (lines()+[lines()[2]], "out-of-order call"),
    (lines()+["Traceback (most recent call last)"], "service failure"),
    (lines()+["PLAN 8 nan 0 1 "+"c"*64], "invalid service record"),
    (lines()+["PLAN 8 2.34 0 0 aabbcc"], "invalid service record"),
])
def test_service_rejects_unjoinable_logs(tmp_path, bad, reason):
    p = tmp_path/"bad.txt"
    p.write_text("\n".join(bad))
    with pytest.raises(ValueError, match=reason):
        parse(p)


def test_latency_aggregates_each_plan_not_each_executed_command():
    def packet(x, count):
        return dict(latency_ms=x, roundtrip_ms=10+x, pack_ms=1, client_ms=9+x, executed=count)
    plans = [({"seed":0, "mode":"D_SHORT"}, [packet(5, 4), packet(15, 1)])]
    results = list(summary(plans))
    assert len(results) == 2
    assert {r["seed"] for r in results} == {0, "all"}
    for r in results:
        assert r["latency_ms_median"] == 10
        assert r["calls"] == 2 and r["executed"] == 5
    plans[0][1][1]["roundtrip_ms"] = -1
    with pytest.raises(ValueError, match="invalid planning duration"):
        list(summary(plans))
