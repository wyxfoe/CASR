import sys
from pathlib import Path
import pytest
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import eval_tacmind_pi as control
from train_rgb_baseline import batch, offsets
from eval_tacmind import validate


@pytest.mark.parametrize("policy", ["act", "diffusion"])
def test_native_batch_has_current_target_at_execution_index(policy):
    t, prev, indices = offsets(20)
    x = torch.arange(20)
    images = torch.zeros(len(t),2,2,2,3,dtype=torch.uint8)
    images[:] = torch.arange(len(t)).reshape(-1,1,1,1,1)
    sample = dict(target=x[indices].unsqueeze(-1),state=x[:len(t),None],
                  images=images,prev=torch.tensor(prev))
    data = batch(sample,policy,torch.tensor([0,1,4]))
    dp = int(policy=="diffusion")
    np.testing.assert_array_equal(data["action"][:,dp:dp+4,0],[[0,1,2,3],[1,2,3,4],[4,5,6,7]])
    assert data["action_is_pad"].sum()==dp
    if dp:
        assert data["action_is_pad"][0,0]
        np.testing.assert_array_equal(data["observation.state"][:,:,0],[[0,0],[0,1],[3,4]])


@pytest.mark.parametrize("mode", ["pi05", "act", "diffusion"])
def test_native_online_input_and_sequence(mode,monkeypatch):
    calls = []
    monkeypatch.setattr(control,"send",lambda sock,**p:calls.append(p))
    n = 16 if mode=="pi05" else 4
    monkeypatch.setattr(control,"receive",lambda sock:dict(target=np.tile(np.arange(n,dtype="f")[:,None],(1,8))))
    r = control.PiRunner(None,mode)
    for seed in (9000,9001):
        r.reset()
        for t in range(9):
            img = torch.full((4,5,3),t,dtype=torch.uint8)
            obs = {"observation.state":torch.full((9,),float(t))}
            obs.update({"observation.images."+k:img for k in control.CAMERAS})
            assert torch.all(r.select_action(obs)==t%4)
            if t%4==0:
                pkt=calls[-1]
                assert set(pkt)=={"key","state","agentview","wristview"}
                np.testing.assert_array_equal(pkt["key"],[seed,t])
                want = [t-1,t] if t and mode=="diffusion" else t
                np.testing.assert_array_equal(pkt["state"][...,0],want)
                np.testing.assert_array_equal(pkt["wristview"][...,0,0,0],want)
    assert len(calls)==6


def test_robustness_needs_resolved_official_environment():
    look = dict(enabled=True,kinds=["camera"],camera_preset="high")
    row = dict(status="completed",seed=9000,steps=1,success=True,goal_status=dict(success=True),
               perturbation=dict(**look,agentview_orbit={"pitch_deg":10.},lighting_runtime=None),
               recording_alignment=dict(matching_control_and_camera_episodes=0))
    r = dict(episodes=[row],score_complete=True,status="completed",successes=1,
             episodes_completed=1,control_hz=20,replan_hz=5,score_type="robustness",
             nominal_recording_alignment=dict(matching_control_and_camera_episodes=80))
    validate(r,[9000],look=look)
    with pytest.raises(ValueError):
        validate(r,[9000])
    row["perturbation"]["agentview_orbit"] = None
    with pytest.raises(ValueError):
        validate(r,[9000],look=look)
