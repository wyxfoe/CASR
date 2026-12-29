import shutil

import pytest

from scripts.four_policy.master.collect import pack, verify_pack
from scripts.four_policy.master.plan import sha


@pytest.mark.skipif(not shutil.which("zstd") or not shutil.which("tar"), reason="lossless archive utilities")
def test_pack_is_exact_and_corruption_aborts(tmp_path):
    source = tmp_path/"raw"
    source.mkdir()
    for i in range(4):
        (source/f"stream_{i}.rgb").write_bytes(bytes(range(i+1))*1024)
    hashes = {f"raw/{p.name}": sha(p) for p in source.iterdir()}
    archive = tmp_path/"packed"/"scene.tar.zst"
    assert pack(tmp_path, archive, hashes) == sha(archive)
    verify_pack(archive, hashes)
    wrong = dict(hashes)
    wrong["raw/stream_2.rgb"] = "0"*64
    with pytest.raises(ValueError):
        verify_pack(archive, wrong)
    assert all(sha(tmp_path/k) == v for k, v in hashes.items())
