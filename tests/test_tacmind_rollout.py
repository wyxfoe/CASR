"""No simulator or model downloads. Exercise the online runner and the rollout guard."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import tacmind_rollout as bridge
from collect_casr_challenge import protocol
from collect_casr_crossed import design
from eval_tacmind import validate
from tacmind_features import camera_image,frames,history,tactile_image


@pytest.mark.parametrize("task,limit", list(zip(bridge.TASKS, (293,422,696,552))))
def test_policy_guard_uses_task_schedule(tmp_path,task,limit):
    import json
    d = tmp_path/"hdf5"/task
    d.mkdir(parents=True)
    (d/"verified.json").write_text(json.dumps({"task":task,"max_steps":limit}))
    last = (limit-1)//4*4
    assert bridge.valid_request(tmp_path,task,9000,last)
    assert not bridge.valid_request(tmp_path,task,9000,last+4)
    assert not bridge.valid_request(tmp_path,task,9000,last-1)
    assert not bridge.valid_request(tmp_path,task,9005,0)
    assert bridge.internal_run(task)==("caps01" if task.startswith("recog") else "pilot01")


def test_online_prefix_and_observation_alignment(monkeypatch):
    sent = []
    monkeypatch.setattr(bridge,"send",lambda sock,**p:sent.append(p))
    def fake_reply(sock):
        return dict(target=np.repeat(np.arange(16,dtype="f")[:,None],8,axis=1))
    monkeypatch.setattr(bridge,"receive",fake_reply)
    run = bridge.Runner(None,"precision/04","query",[9000,9001])
    for seed in (9000,9001):
        run.reset()
        for t in range(37):
            img = torch.full((30,18,3),t,dtype=torch.uint8)
            obs = {"observation.state":torch.full((9,),float(t))}
            obs.update({"observation.images."+k:img for k in run.tactile_views})
            out = run.select_action(obs)
            assert out.shape==(1,8) and (out==t%4).all()
            if t%4==0:
                p = sent[-1]
                assert set(p)=={"state","touch","rgb","key"}
                np.testing.assert_array_equal(p["key"],[0,2,seed,t])
                np.testing.assert_array_equal(p["state"][:,0],history(t,9))
                np.testing.assert_array_equal(p["touch"][:,1,0,0],history(t))
                np.testing.assert_array_equal(p["rgb"][:,1,0,0,0],frames(t))
    assert len(sent)==20


def test_native_rgb_preprocessing_is_same_as_cache():
    raw = np.random.default_rng(12).integers(0,256,size=(4,64,80,3),dtype="uint8")
    obs = {"observation.state":torch.zeros(9)}
    obs.update({"observation.images."+k:torch.from_numpy(v)
                for k,v in zip(bridge.CAMERAS+bridge.PADS,raw)})
    _,rgb,pads = bridge.preprocess(obs)
    np.testing.assert_array_equal(rgb,np.stack([camera_image(x) for x in raw[:2]]))
    np.testing.assert_array_equal(pads,np.stack([tactile_image(x) for x in raw[2:]]))


def test_partial_or_shifted_results_cannot_be_scored():
    rows = [dict(status="completed",seed=i,steps=100,success=False,goal_status={"success":False},
                 recording_alignment={"matching_control_and_camera_episodes":80}) for i in bridge.SEEDS]
    report = dict(episodes=rows,score_complete=True,status="completed",successes=0,
                  episodes_completed=5,control_hz=20,replan_hz=5)
    validate(report)
    for broken in (dict(episodes=rows[:-1]),dict(successes=1),dict(score_complete=False),
                   dict(episodes=rows[::-1]),dict(control_hz=60)):
        with pytest.raises(ValueError):
            validate({**report,**broken})
    rows[1]["recording_alignment"]["matching_control_and_camera_episodes"]=79
    with pytest.raises(ValueError):
        validate(report)


def test_extra_geometries_do_not_use_original_test():
    plan = protocol()
    assert len(plan["geometry"])==12
    assert not set(plan["groups"]).intersection(sum(design().values(),[]))
    assert plan["transfer"]==48 and plan["prefix"]==510
