"""Controls for the matched video banks, command cohort and pi0.5 pairing."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_content_preserves_axes_and_addresses():
    from casr_memory import content
    from train_fr3_space import collapse_space
    x = np.arange(128*3).reshape(2,64,3).astype("f")
    y = x.reshape(2,2,2,16,3)
    assert content(x,"full") is x
    for view,dims in (("time_mean",(2,)),("space_mean",(3,)),("global_mean",(1,2,3))):
        z = content(x.astype(np.float16),view)
        assert z.shape==x.shape and z.dtype==np.float16
        expected = np.broadcast_to(y.mean(dims,keepdims=True),y.shape)
        np.testing.assert_array_equal(expected,z.reshape(y.shape))
    np.testing.assert_array_equal(collapse_space(torch.from_numpy(x)).numpy(),content(x,"space_mean"))
    with pytest.raises(ValueError):
        content(x[:,:32],"global_mean")


def test_command_schedule_no_scene_overlap():
    from collect_openvitac_native import schedule
    import random
    spec = schedule()
    split,ids = spec["split"],spec["seeds"]
    assert [len(split[k]) for k in ("train","val","reserved")]==[16,2,2]
    assert len(set(ids.values()).union(spec["control_scenes"]))==24
    for seeds in [[ids[i] for i in rows] for rows in split.values()]+[spec["control_scenes"]]:
        assert sum(random.Random(s).choice([0,1]) for s in seeds)*2==len(seeds)


@pytest.mark.parametrize("final",[31,32])
def test_command_record_alignment(final):
    from collect_openvitac_native import validate
    n = 16
    commands = np.arange(final*8).reshape(final,8).astype("f")
    ticks = np.minimum(np.arange(0,2*n+1,2),final)
    state = np.zeros((n+1,8))
    data = dict(state=state[:-1],post=state[1:],video=np.zeros((n,2,256,256,3),dtype="u1"),
                commands=commands,touch=np.zeros((n,2,28,16),dtype="u1"),
                ticks=np.column_stack([ticks[:-1],ticks[1:]]),target=commands[ticks[1:]-1])
    validate(data)
    data["target"][2] = commands[4]
    with pytest.raises(AssertionError):
        validate(data)


def test_pi_common_noise_not_common_output():
    from train_tacmind_pi import epsilon
    from train_tacmind import noise
    task,ids = "precision/04",[(9,0),(42,20)]
    for draw in (0,3):
        x = epsilon(draw,task,ids)
        y = torch.stack([noise(draw,task,*row) for row in ids])
        torch.testing.assert_close(x[:,:,:8],y,atol=0,rtol=0)
        assert not torch.equal(x[:,:,8:16],y)
