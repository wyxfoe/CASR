import csv
import pytest

from pathlib import Path
from importlib import import_module


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return import_module("adaptive_packet")


def test_whitelist_numeric_packet(api):
    secure = api.secure
    raw = b"task,model,score\nT,hybrid,0.123456\n"
    assert secure(raw) == raw
    for secret in (b"username:password", b"/home/test/run", b"GPU-12345678", b"token=foo",
                   b"-----BEGIN PRIVATE KEY-----", b"ubuntu@host", b"/run/user/1000/x",
                   b"https://u:login@host/stream"):
        with pytest.raises(ValueError):
            secure(raw+secret)


def test_full_typed_episode_join(tmp_path, api):
    index, reconcile = api.index, api.reconcile
    r = dict(task="recog07",mode="D",seed=0,scene=9000,success=False,steps=552,
             checkpoint_sha256="a",receipt_sha256="b",video_sha256="c",score_sha256="d",
             video_frames=553)
    def put(stem, **fields):
        row = {**r, **fields}
        with (tmp_path / (stem+".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerow(row)
    put("episodes")
    put("archive_index", frames=553)
    put("videos", status="verified", decoded_frames=553)
    assert reconcile(tmp_path,tmp_path,tmp_path,False) == 1
    with pytest.raises(ValueError, match="incomplete media"):
        reconcile(tmp_path,tmp_path,tmp_path,True)
    with pytest.raises(ValueError, match="duplicate episode"):
        index([r,r])
    put("videos", status="verified", decoded_frames=552)
    with pytest.raises(ValueError, match="clock mismatch"):
        reconcile(tmp_path,tmp_path,tmp_path,False)
    put("videos", status="verified", decoded_frames=553, success=True)
    with pytest.raises(ValueError, match="evidence mismatch"):
        reconcile(tmp_path,tmp_path,tmp_path,False)
