"""Time alignment and split checks for nominal native external baselines."""
from collections import Counter,deque
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from eval_openvitac_native import schedule,sensor_packet
from report_tacmind_generalization import aggregate
from train_native_rgb import executed
from univtac_data import aligned,sensors


def test_two_adjacent_camera_observations_only():
    rows=deque((np.full(8,i),np.full((2,1,1,3),i),np.full((2,28,16),99)) for i in range(32))
    packet=sensor_packet(rows,"diffusion")
    assert set(packet)=={"rgb","state"}
    np.testing.assert_array_equal(packet["state"][:,0],[30,31])
    np.testing.assert_array_equal(packet["rgb"][:,0,0,0,0],[30,31])
    assert sensor_packet(rows,"vision")["rgb"][:,0,0,0,0].tolist()==[25,27,29,31]
    acts=np.arange(16*8).reshape(16,8)
    np.testing.assert_array_equal(executed(acts,"act"),acts[:8])
    np.testing.assert_array_equal(executed(acts,"diffusion"),acts[1:9])


def test_native_orders_and_labels():
    cases=schedule("weight_classification",False,"rgbnative01")
    assert len(set(cases))==len(cases)==8
    assert Counter(x[1] for x in cases[::2])=={"act":2,"diffusion":2}
    q=np.arange(30*8,dtype="f").reshape(-1,8)
    x,y=aligned(q)
    np.testing.assert_array_equal(x,q[:-1])
    np.testing.assert_array_equal(y,q[1:])
    view=np.zeros((270,480,3),dtype="u1")
    pad=np.zeros((240,320,3),dtype="u1")
    state,views,tactile=sensors(np.arange(9),[view,view],[pad,pad])
    assert state.tolist()==list(range(8)) and views.shape==(2,256,256,3) and tactile.shape==(2,28,16)
    with pytest.raises(ValueError):
        sensors(np.arange(8),[view,view],[pad,pad])


def test_official_presets_keep_repeated_geometry_denominator():
    rows=[dict(look=look,mode="query",scene=s,success=(s<=9001),family="lighting",
               nominal_success=(s<=9002)) for look in ("warm","cool") for s in range(9000,9005)]
    last, = (r for r in aggregate(rows) if r["unit"]=="all")
    assert last["scenes"]==5 and last["n"]==10 and last["lost"]==2 and last["successes"]==4
    with pytest.raises(ValueError):
        aggregate(rows+rows[:1])
    with pytest.raises(ValueError):
        aggregate(rows[:-1])
