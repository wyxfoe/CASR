"""CPU-only fixtures, independent of the private raw or replay directories."""
import io
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np
import pytest

from scripts.casr_st.features.natural import prepare, schedule


@pytest.mark.parametrize("mode", ["NF", "D", "V"])
def test_packet_preprocessing_and_actual_wire_schema(mode, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts"))
    import adaptive_sensors

    frame = dict(agentview=23, wristview=88, gsmini_left=9, gsmini_right=17)
    pixels = {k: {0: np.full((12, 12, 3), value, np.uint8)} for k, value in frame.items()}
    hashes = {k: prepare.fingerprint(v[0]) for k, v in pixels.items()}
    index = [dict(t=0, scene_seed=9000, sha256=hashes)]
    observation = prepare._observation(index, pixels, np.zeros((1, 9)), 9000, 0)
    source = adaptive_sensors.pack_history([observation] * 32)
    digests = {k: prepare.fingerprint(x) for k, x in source.items()}
    stored = prepare._decode(source, mode, digests)
    assert ("touch" in stored) == (mode != "V")
    assert stored["rgb"][0, :, 0, 0, 0].tolist() == [23, 88]
    if mode != "V":
        assert stored["touch"][0, :, 0, 0].tolist() == [9, 17]
    with pytest.raises(ValueError, match="touch differs"):
        prepare._decode(source, mode, dict(digests, touch="wrong"))


def test_six_reuse_keys_are_excluded_even_with_multiple_events():
    old = [dict(mode="NF", seed="1", scene=str(scene), t=str(t), source="reuse_example")
           for scene, times in ((9104, [52, 64]), (9106, [52, 72, 120, 152])) for t in times]
    new = [dict(old[0], t="48", source="natural_replay"),
           dict(old[0], seed="0", source="natural_replay"),
           dict(old[0], mode="D", source="natural_replay")]
    assert schedule.selected(old + new) == new
    for item in old:
        with pytest.raises(ValueError, match="reuse"):
            schedule.selected([dict(item, source="natural_replay")])


@pytest.mark.skipif(not shutil.which("zstd"), reason="zstd CLI needed for archive input")
def test_stream_only_retains_requested_pixels_and_validates_digest(tmp_path):
    data = np.arange(3 * 448 * 448 * 3, dtype=np.uint8).reshape(3, 448, 448, 3)
    data[1] += 2
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as stream:
        for key, content in (("raw/agentview.rgb", data.tobytes()), ("frames.json", b"[]")):
            entry = tarfile.TarInfo("./" + key)
            entry.size = len(content)
            stream.addfile(entry, io.BytesIO(content))
    path = tmp_path / "example.tar.zst"
    path.write_bytes(subprocess.check_output(["zstd", "-qc"], input=raw.getvalue()))
    meta = dict(archive_sha256=schedule.sha(path), steps=2)
    hashes, images = prepare._archive(path, tmp_path, meta, {1})
    assert hashes["raw/agentview.rgb"] == prepare.fingerprint(data)
    assert set(images["agentview"]) == {1}
    np.testing.assert_array_equal(images["agentview"][1], data[1])
    assert not (tmp_path / "raw").exists()
    assert (tmp_path / "frames.json").read_bytes() == b"[]"
    with pytest.raises(ValueError, match="wrong archive"):
        prepare._archive(path, tmp_path, dict(meta, archive_sha256="0"*64), {0})


def test_atomic_receipt_and_wrong_model(tmp_path):
    out = tmp_path / "T_353"
    with schedule.publish(out, dict(key="T_353", mode="NF")) as work:
        (work / "input").write_bytes(b"abc")
        assert not out.exists()
    assert schedule.verified(out, dict(mode="NF"))["key"] == "T_353"
    with pytest.raises(ValueError, match="wrong identity"):
        schedule.verified(out, dict(mode="D"))
    (out / "input").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed payload"):
        schedule.verified(out, dict(mode="NF"))
    with pytest.raises(ValueError, match="occupied"):
        with schedule.publish(out, {}):
            pass
