"""Check replan, command and sensor timing with a deterministic 17-tick simulation stub."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from eval_openvitac_native import schedule,trial
from openvitac_policy import sim_targets
from report_openvitac_native import trace
from tacmind_rollout import MODES,read,receive,send


def test_balanced_online_orders():
    cases = schedule("weight_classification",False)
    assert len(cases)==len(set(cases))==16
    assert set(m for _,m in cases)==set(MODES)
    assert all(len(set(m for _,m in cases[i::4]))==4 for i in range(4))
    assert Counter(s for s,_ in cases)=={7800:4,7804:4,7801:4,7807:4}


def test_native_replan_history_and_official_early_success(tmp_path,monkeypatch):
    def obs(t):
        return SimpleNamespace(state=np.full(8,t,dtype="f"),ee_pos=np.zeros(3))
    def encode(x):
        return x.state,np.zeros((2,1,1,3),dtype="u1"),np.zeros((2,1,1),dtype="u1")
    monkeypatch.setattr("eval_openvitac_native.observe",encode)
    class Env:
        max_steps = 80
        scene = SimpleNamespace(arm=SimpleNamespace(joint_names=list(range(9))))
        t = 0
        def reset(self,seed):
            return obs(0)
        def step(self,x):
            self.t += 1
            item = obs(self.t)
            item.raw = SimpleNamespace(action=np.r_[x,x[-1]])
            return SimpleNamespace(obs=item,success=self.t==17,truncated=False)
    task = SimpleNamespace(embodiment=SimpleNamespace(arm=SimpleNamespace(arm_joints=range(7)),
                                                     gripper=SimpleNamespace(joints=(7,8))))
    plan = dict(variants=list(MODES),weights={"query":"training_s0"},task="pull_drawer")
    a,b = socket.socketpair()
    with a,b,ThreadPoolExecutor(max_workers=1) as pool:
        def infer():
            for i in range(2):
                data = receive(b)
                assert data["key"].tolist()==[2,7800,i*8]
                assert data["state"][-1,0]==16*i
                y = np.full((16,8),.5,dtype="f")
                send(b,target=sim_targets(y[:8]),block=y)
        future = pool.submit(infer)
        assert trial(Env(),task,a,7800,"query",plan,tmp_path)==2
        future.result(timeout=5)
    row = read(tmp_path/"7800_query.json")
    assert row["success"] and row["ticks"]==17 and row["controls"]==9
    result = trace(tmp_path/"7800_query.npz",row)
    assert not result["measured_difference_ticks"] and not result["raw_gripper_clips"]
