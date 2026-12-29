"""No evaluation or robot inputs. Synthetic keys exercise partial snapshots only."""
from itertools import product, combinations

import pytest
import adaptive_live as live


def test_paired_clusters_weight_scenes_not_remaining_keys():
    x=live.paired_stat([(1,1),(1,1),(1,1),(2,-1)])
    assert x["delta_pp"]==0 and x["pooled_pp"]==50
    assert (x["low_pp"], x["high_pp"])==(-100,100)
    assert live.paired_stat([(2,1)])["low_pp"] is None
    assert live.paired_stat([])["delta_pp"] is None


def test_reordered_interaction():
    for values in product((0,1),repeat=4):
        z=dict(zip(live.FOUR,values))
        e=live.effects(z)
        assert e[live.INTERACTION]==z["Full"]+z["V"]-z["D"]-z["NF"]


def test_partial_quartet_does_not_remove_independent_pairs():
    block={("T2",9100,0):{m:dict(success=int_value) for m,int_value in zip(live.FOUR, "0011")},
           ("T2",9100,1):{"V":dict(success="1"), "NF":dict(success="0")}}
    resets={(*k,a,b): (a,b)!=("D","Full") for k,g in block.items() for a,b in combinations(sorted(g),2)}
    c,p,stats=live.quartet(block,resets)
    assert c[1]["missing"]=="D Full" and c[1]["strict"] is None
    assert c[0]["common"] and not c[0]["strict"]
    def n(d,s):
        return next(x["pairs"] for x in stats if x["design"]==d and x["subset"]==s and x["seed"]=="all"
                    and x["contrast"]=="NF-V" and x["queue"]=="T2")
    assert n("quartet","all")==1 and n("quartet","strict")==0 and n("available_pair","strict")==2
    assert len(p)==5


def test_ineligible_lifts_and_unconfirmed_time_keep_denominators():
    example=dict(success="False",correct_lift="0",no_clear_selection="1",selection_request_t="",
                 first_touch_tick="",first_rejection_confirm_i="",selection_target="-1",
                 rejection_num="0",rejection_den="1",rejection_unknown="2",rejection_ineligible="3",
                 reexploration_num="0",reexploration_den="0",reexploration_unknown="1",
                 reexploration_ineligible="5")
    a=live.classify(example)
    assert a["early"]==(0,0,1,0) and a["place"]==(0,0,0,1)
    assert a["reject"]==(0,1,2,3) and a["choose_again"]==(0,0,0,1)
    example.update(no_clear_selection="0",first_touch_tick="62",selection_request_t="12",
                   selection_target="1",first_rejection_confirm_i="13")
    a=live.classify(example)
    assert a["early"]==(1,1,0,0) and a["choose_again"]==(0,1,0,0)
    with pytest.raises(ValueError):
        live.classify(dict(example, rejection_num="2"))


def test_no_expansion_of_delivery_scope(monkeypatch, tmp_path):
    import adaptive_publication as a
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    monkeypatch.setattr(a, "Packet",lambda *_: SimpleNamespace(draft=False))
    monkeypatch.setattr(a, "render_results",lambda *_: "data")
    monkeypatch.setattr(a, "render_video_index",lambda *_: "clips")
    for name in ("render_paper","render_english"):
        monkeypatch.setattr(a,name,Mock(side_effect=AssertionError("not a current deliverable")))
    monkeypatch.setattr(sys,"argv",["adaptive_publication","--data",str(tmp_path),"--out",str(tmp_path/"checked")])
    a.main()
    assert {p.name for p in (tmp_path/"checked").iterdir()}=={"RESULTS.md","video_index.md"}
