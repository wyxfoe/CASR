"""Offline contracts for the paired control and TacMind development studies."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from openvitac_commands import requested, summarize_error
from tacmind_features import frames, history, windows
from train_tacmind import controls, noise, project


def test_terminal_command_is_repeated_for_a_partial_pair():
    u = np.arange(5*8,dtype="f").reshape(5,8)
    q = u*2
    np.testing.assert_array_equal(requested("command120",q,u),u)
    np.testing.assert_array_equal(requested("command60",q,u),u[[1,1,3,3,4]])
    x = requested("state60",q,u)
    np.testing.assert_array_equal(x[:,:7],q[[1,1,3,3,4],:7])
    np.testing.assert_allclose(x[:,7],.039)
    assert summarize_error(q,q)["joint_mrad"] == 0
    with pytest.raises(ValueError):
        requested("nonsense",q,u)


def test_tacmind_current_action_and_pre_action_history():
    x = np.arange(40*9,dtype="f").reshape(40,9)
    y = np.arange(40*8,dtype="f").reshape(40,8)
    c,targets = windows(x,y)
    assert c.shape==(25,36) and targets.shape==(25,16,8)
    np.testing.assert_array_equal(targets[0],y[:16])
    np.testing.assert_array_equal(targets[-1],y[-16:])
    np.testing.assert_array_equal(c[:, :9],x[:25])
    assert not c[0,9:].any()
    np.testing.assert_array_equal(c[8,27:],x[8]-x[0])
    np.testing.assert_array_equal(history(0),np.zeros(32))
    np.testing.assert_array_equal(history(33),np.arange(2,34))
    x[12:] = -1
    np.testing.assert_array_equal(c[:12],windows(x,y)[0][:12])


def test_temporal_controls_keep_the_current_frame_and_causality():
    times = np.arange(40)
    for view in ("full","single","repeat","shuffle"):
        k = frames(times,view)
        assert np.all(k<=times[:,None]) and np.all(k>=0)
        np.testing.assert_array_equal(k[:,-1],times)
    np.testing.assert_array_equal(frames(times,"full")[:,[1,2,0,3]],frames(times,"shuffle"))
    np.testing.assert_array_equal(frames(10,"single"),[10,10])
    np.testing.assert_array_equal(frames(10,"repeat"),[10,10,10,10])


def test_single_frame_keeps_both_cameras_and_latest_position():
    class Memory:
        @staticmethod
        def project(x):
            return x[:,:,:1]+torch.arange(64)[None,:,None]
    v = torch.zeros(2,32,1024)
    v[:,16:] = 100
    y = project(Memory(),v)
    assert y.shape==(2,32,1)
    torch.testing.assert_close(y[0,:,0],torch.cat((torch.arange(16,32),torch.arange(148,164))).float())


def test_matched_noise_and_training_only_ridge():
    x = np.random.default_rng(7).normal(size=(55,36)).astype("f")
    y = np.random.default_rng(8).normal(size=(55,16,8)).astype("f")
    a = controls(x,y,50)
    y[50:] += 1e5
    b = controls(x,y,50)
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    args = ("precision/04",20001,17)
    torch.testing.assert_close(noise(1,*args),noise(1,*args))
    assert not torch.equal(noise(1,*args),noise(2,*args))
