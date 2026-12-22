"""Bounded roundtrip between model and environment. No privileged inputs or untrusted objects."""
from pathlib import Path
import socket
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from casr_stdio import Channel
from eval_tacmind_pi import PiRunner
from openvitac_transfer import receive,send


def test_numeric_channel_fragmentation_and_timeout():
    a,b = socket.socketpair()
    with a,b,ThreadPoolExecutor(max_workers=1) as pool:
        data = np.arange(640*480*3,dtype="u1").reshape(480,640,3)
        ch = Channel(a.fileno(),a.fileno(),timeout=3)
        result = pool.submit(receive,b)
        send(ch,agentview=data)
        np.testing.assert_array_equal(result.result(timeout=4)["agentview"],data)
        with pytest.raises(TimeoutError):
            Channel(b.fileno(),b.fileno(),timeout=.01).recv(1)


def test_pi_packet_cadence_and_current_only():
    a,b = socket.socketpair()
    with a,b,ThreadPoolExecutor(max_workers=1) as pool:
        def model():
            for i in (0,4):
                packet = receive(b)
                assert set(packet)=={"key","state","agentview","wristview"}
                assert packet["key"].tolist()==[9000,i]
                assert packet["state"][0]==i
                send(b,target=np.arange(i,i+16,dtype="f")[:,None].repeat(8,1))
        future = pool.submit(model)
        client = PiRunner(Channel(a.fileno(),a.fileno(),timeout=4))
        client.reset()
        for i in range(6):
            obs = {"observation.state":torch.full((9,),float(i))}
            for view in ("agentview","wristview"):
                obs["observation.images."+view] = torch.ones(10,10,3,dtype=torch.uint8)
            assert torch.all(client.select_action(obs)==i)
        future.result(timeout=4)
        assert len(client.rows)==6 and len(client.latencies)==2
