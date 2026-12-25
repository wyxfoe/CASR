"""CPU contract tests only. Synthetic tensors are strictly confined to these tests."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import bench_visual64_run as run
from bench_visual64_common import CONFIGS, dump, packet, read, schedule, seal, verify
from bench_visual64_model import temporal_pool


@pytest.mark.parametrize("frames", [4,16,32])
def test_time_groups_and_camera_space_order(frames):
    # A different exact integer for each camera, tubelet, row and column.
    n = frames//2
    ids = torch.arange(2*n*16, dtype=torch.float16).view(1,-1,1).expand(-1,-1,1024).contiguous()
    ids[:,:,1] *= -1
    result = temporal_pool(ids,frames)
    assert result.shape == (1,64,1024) and result.dtype == torch.float16
    assert result.numel()*result.element_size() == 128*1024
    if frames == 4:
        assert result is ids
    for cam in range(2):
        for group in range(2):
            for cell in range(16):
                source = [(cam*n + tt)*16 + cell for tt in range(group*n//2,(group+1)*n//2)]
                actual = result[0,cam*32+group*16+cell]
                assert torch.equal(actual, ids[0,source].float().mean(0).half())


def test_fp32_accumulation_and_bad_layout():
    x = torch.full((1,512,1024), 60000.,dtype=torch.float16)
    assert torch.all(temporal_pool(x,32) == 60000.)
    for v,t in [(x,16), (x,4), (x[:,:128],8), (x.float(),32), (x.reshape(2,256,1024),16)]:
        with pytest.raises(ValueError):
            temporal_pool(v,t)


def test_frame_selection_and_no_future_input():
    a = dict(rgb=np.arange(32)[None], touch=np.arange(32)[None], state=np.arange(23,32)[None])
    for k,(n,d) in CONFIGS.items():
        inputs = packet(a,0,k)
        assert inputs["rgb"].tolist() == [31-i*d for i in reversed(range(n))]
        assert inputs["touch"].tolist() == list(range(32))
        assert inputs["state"].tolist() == list(range(23,32))
    a["rgb"] = np.arange(4)[None]
    with pytest.raises(ValueError):
        packet(a,0,"L4")


def test_latin_square_and_request_order():
    for r in range(1,5):
        assert sorted(CONFIGS,key=lambda k:schedule(r,k)) == list(CONFIGS)[r-1:]+list(CONFIGS)[:r-1]
    for cfg in CONFIGS:
        assert sorted(schedule(r,cfg) for r in range(1,5)) == [1,2,3,4]
    job = dict(run_id="r",position=2,config="L4",round=1,attempt=1)
    rows = [run.identifiers(job,i,(None,None,None,dict(episode="x",t=32,noise_sha256="y"))) for i in range(40)]
    assert [r["index"] for r in rows] == list(range(20))*2
    assert [r["repeat"] for r in rows] == [1]*20+[2]*20


def test_reject_duplicate_and_changed_sha(tmp_path):
    dump(tmp_path/"a.json", {"v":3})
    seal(tmp_path, {"a.json"})
    verify(tmp_path, {"a.json"})
    with pytest.raises(FileExistsError):
        dump(tmp_path/"a.json", {"v":4})
    assert read(tmp_path/"a.json") == {"v":3}
    (tmp_path/"a.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        verify(tmp_path, {"a.json"})
    a = run.parse_args(["check","--root","X","--pack","P","--out",str(tmp_path)])
    with pytest.raises(FileExistsError):
        run.execute(a)


def test_missing_lease_never_queries_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"device_count",lambda:pytest.fail("unauthorized CUDA access"))
    with pytest.raises(ValueError, match="leased"):
        run.validate_host()


@pytest.mark.parametrize("option", [("--round","0"), ("--round","5"), ("--attempt","0"), ("--config","R4d8")])
def test_reject_extra_jobs(option):
    with pytest.raises(SystemExit):
        run.parse_args(["measure","--root","X","--pack","P","--out","Q","--checks","C",
                        "--round","2","--attempt","1","--config","L16",*option])


def test_preflight_is_required(tmp_path):
    dump(tmp_path/"shape_checks.json", {"rows":[], "passed":True})
    dump(tmp_path/"perf_env.json", {"environment":{}})
    seal(tmp_path, run.CHECK_FILES, stage="check", pack_sha256=run.PACK_SHA)
    with pytest.raises(ValueError, match="preflight"):
        run.preflight(tmp_path)
