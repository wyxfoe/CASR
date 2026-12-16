"""Physical probe checks, independent of the Isaac Python runtime."""
import sys
from dataclasses import dataclass
from pathlib import Path
import socket

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from openvitac_transfer import change_layout, pack_history, result_metrics, send, receive
from report_openvitac_retrieval import contrasts


def test_transfer_swaps_only_plate_positions():
    @dataclass(frozen=True)
    class Actor:
        id: str
        pos: tuple
    @dataclass(frozen=True)
    class Spec:
        actors: tuple
    a=Spec((Actor('blue_plate',(.45,.08)),Actor('yellow_plate',(.45,-.08)),Actor('block',(.3,0))))
    b=change_layout(a,True)
    assert [k.id for k in a.actors]==[k.id for k in b.actors]
    assert a.actors[0].pos==b.actors[1].pos and a.actors[2]==b.actors[2]
    assert change_layout(b,True)==a


def test_policy_packet_has_causal_sensor_history_only():
    samples=[(np.array([i]), np.array([i]), np.array([i])) for i in range(32)]
    packet=pack_history(samples)
    assert set(packet)=={'state','rgb','touch'}
    assert packet['rgb'].ravel().tolist()==[25,27,29,31]
    assert packet['state'].ravel().tolist()==list(range(23,32))
    assert packet['touch'].ravel().tolist()==list(range(32))
    a,b=socket.socketpair()
    with a,b:
        send(a,**packet)
        result=receive(b)
        for k,v in packet.items():
            np.testing.assert_array_equal(result[k],v)


def test_displacement_uses_goal_side_and_object_motion():
    hand=np.array([[0,0,1],[0,.04,1]])
    block=hand*np.array([1.,.5,1.])
    normal=result_metrics(block,hand,np.array([0,.08,0]))
    other=result_metrics(block,hand,np.array([0,-.08,0]))
    assert normal['signed_object_y_mm']==pytest.approx(20)
    assert normal['signed_hand_y_mm']==pytest.approx(40)
    assert other['signed_object_y_mm']==pytest.approx(-20)


def test_mask_interaction_is_difference_of_paired_differences():
    effects=contrasts(dict(native=5.,q_other=6.,r_other=10.,q_same=5.,r_same=7.,
                       target=8.,foil=6.,q_other_target=9.,q_other_foil=8.5))
    assert effects['interaction']==pytest.approx(1.5)
    assert effects['residual_class']==pytest.approx(3.)
