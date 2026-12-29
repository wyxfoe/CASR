import hashlib
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

from four_policy.audit.packets import packed, sensor_stream


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_sensor_checks_exact_history_and_reset_repeat():
    rows = [bytes([t, t+1]) for t in range(6)]
    stream = b"".join(rows)
    frames = [{"sha256": {"left": digest(b)}} for b in rows]
    requests = [{"input_sha256": {"left": digest(rows[a]+rows[b])}} for a, b in ((0, 0), (3, 4))]
    sensor_stream(BytesIO(stream), "left", digest(stream), frames, requests, 2)
    requests[1]["input_sha256"]["left"] = digest(rows[4]+rows[4])
    with pytest.raises(ValueError, match="two-frame"):
        sensor_stream(BytesIO(stream), "left", digest(stream), frames, requests, 2)


@pytest.mark.skipif(not shutil.which("zstd"), reason="packed raw stream decoder unavailable")
def test_sequential_packed_inventory(tmp_path):
    raw = BytesIO()
    with tarfile.open(mode="w", fileobj=raw) as writer:
        for name in ("raw/l.rgb", "raw/r.rgb"):
            entry = tarfile.TarInfo(name)
            entry.size = 3
            writer.addfile(entry, BytesIO(b"abc"))
    archive = tmp_path/"episode.tar.zst"
    archive.write_bytes(subprocess.run(["zstd", "-qc", "-T1"], input=raw.getvalue(), capture_output=True,
                                       check=True, cwd=Path.cwd()).stdout)
    seen = {}
    packed(archive, {"raw/l.rgb": 3, "raw/r.rgb": 3}, lambda f, src: seen.update({f: src.read()}))
    assert seen == {"raw/l.rgb": b"abc", "raw/r.rgb": b"abc"}
    with pytest.raises(ValueError, match="inventory"):
        packed(archive, {"raw/l.rgb": 3}, lambda f, src: src.read())
    assert list(tmp_path.iterdir()) == [archive]
