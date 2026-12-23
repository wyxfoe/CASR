from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from report_physical import first_run,classify,native_events


def test_evidence_uses_native_block_ids():
    import pytest
    from casr_physical_record import scorer_objects
    for field, a, b, suffix in (("weight", "light", "heavy", "_block"),
                                 ("hardness", "soft", "hard", "_red_block")):
        for label, other in ((a,b), (b,a)):
            meta = {field+"_label": label}
            assert scorer_objects(meta, label+suffix) == (field+"_classification", label, other+suffix)
            with pytest.raises(ValueError):
                scorer_objects(meta, other+suffix)


def test_physical_no_motion_and_sustained_states():
    assert [classify(d) for d in (-10.1,-10,0,10,10.1)]==[-1,0,0,0,1]
    assert first_run([False,True,False,True,True],2)==3
    assert first_run([True]*5,6) is None


def test_placement_alone_not_task_success():
    n = 50
    pos = np.full((n,3),[.38,0,.004])
    pos[14:34,2] = .050
    pos[20:,:2] = [.45,.08]
    pos[34:,2] = .009
    d = dict(tick=np.arange(n),xyz=pos,quat=np.tile([0,0,0,1],(n,1)),pad_valid=np.ones(n),
             stale=np.zeros(n),contact_vertices=np.zeros((n,2)),state=np.zeros((n,8)),
             other_xyz=pos.copy(),pad_step=np.arange(n),ee=np.zeros((n,3)))
    d["contact_vertices"][6:34] = 20
    d["state"][35:,7] = .038
    m = dict(n=n-1,goal=[.45,.08,.002],other_goal=[.45,-.08,.002],arm="query",seed=7800,
             label="light",target_plate="blue_plate",success=False,truncated=True)
    stats = native_events(d,m)
    assert stats["correct_classification"] and stats["retention"] and stats["correct_placement"]
    assert not stats["success"] and stats["failure_stage"]=="retract_gate" and stats["score_reproduced"]
    d["ee"][-1,2] = .230
    stats = native_events(d,dict(m,success=True,truncated=False))
    assert stats["success"] and stats["score_reproduced"]
