"""Pre-claim disk protection and immutability of the two-store path."""
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.casr_st.controller.collect import migrate
from scripts.casr_st.controller.issue import room_for_next
from adaptive_plan import sha


def test_local_issue_backpressure(monkeypatch, tmp_path):
    jobs=[dict(mode="V_SHORT", seed=0, scene=9000)]
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=9 << 30))
    assert not room_for_next(tmp_path, jobs, 0)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=11 << 30))
    assert room_for_next(tmp_path, jobs, 2)
    assert not room_for_next(tmp_path, jobs, 3)
    c = tmp_path / "control"
    (c/"finals").mkdir(parents=True)
    (c/"collected").mkdir()
    name = "V_SHORT_s0_9000"
    (c/"finals"/(name+".json")).write_text(json.dumps(dict(receipt="abc")))
    mark = c/"collected"/(name+".json")
    proof = dict(verified=True, mirrors=2, members_verified=16, key=name, receipt_sha256="abc")
    mark.write_text(json.dumps(proof))
    assert room_for_next(tmp_path, jobs, 3)
    mark.write_text(json.dumps(dict(proof, mirrors=1)))
    with pytest.raises((ValueError, RuntimeError)):
        room_for_next(tmp_path, jobs, 3)


def test_raw_scratch_requires_own_verified_evidence(tmp_path):
    rel = Path("rollout/recog07/V_SHORT_s0/9000")
    folder=tmp_path/rel
    (folder/"raw").mkdir(parents=True)
    files = [folder/"raw"/(k+".rgb") for k in
             ("agentview","wristview","gsmini_left","gsmini_right")]
    for p in files:
        p.write_bytes(b"original")
    receipt=folder/"completed.json"
    receipt.write_text(json.dumps(dict(run_id=tmp_path.name, archive_complete=True,
                                       sha256={str(p.relative_to(folder)):sha(p) for p in files})))
    raw = tmp_path/"bundle.tar.zst"
    raw.write_bytes(b"checked")
    result=dict(archive=raw.name, archive_sha256=sha(raw), receipt_sha256=sha(receipt),
                members_verified=16, mirrors=2, verified=True)
    for patch in (dict(mirrors=1),dict(verified=False),dict(receipt_sha256="unexpected")):
        with pytest.raises((ValueError, RuntimeError)):
            migrate(tmp_path, None, rel, dict(result, **patch))
        assert all(p.exists() for p in files) and raw.is_file()
    migrate(tmp_path, None, rel, result)
    assert all(not p.exists() for p in files) and receipt.is_file() and not raw.exists()


def test_desktop_shell_syntax():
    base=Path(__file__).resolve().parents[2]/"scripts"/"casr_st"
    for name in ("controller/desktop.sh","rollout/sim.sh"):
        subprocess.run(["bash","-n",str(base/name)],check=True)
