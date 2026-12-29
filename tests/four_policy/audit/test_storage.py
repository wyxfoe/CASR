import json
import struct

import pytest

from four_policy.audit.storage import inspect, vt_buffers


def test_unavailable_files_are_not_verified(tmp_path):
    result = inspect(tmp_path, "cap", "V", 0)
    assert {"manifest.json", "model.pt", "predictions.npz"} <= set(result["missing"])
    assert "normalization_sha256" not in result
    assert not result["sha256"]


def test_check_actual_safetensors_buffers(tmp_path):
    stats = {}
    hdr = {f"model.backbone.{name}.conv1.weight": {} for name in ("rgb", "left", "right")}
    contents = bytearray()
    names = ["observation.state", "action"] + ["observation.images." + name
                                             for name in ("front", "wrist", "left", "right")]
    for source in names:
        size = 3 if "images" in source else 8
        stats[source] = {"mean": [0.] * size, "std": [1.] * size}
        groups = ["normalize_inputs"] if source != "action" else ["normalize_targets", "unnormalize_outputs"]
        for prefix in groups:
            for component, v in stats[source].items():
                name = f"{prefix}.buffer_{source.replace('.', '_')}.{component}"
                offset = len(contents)
                contents.extend(struct.pack(f"<{size}f", *v))
                hdr[name] = dict(data_offsets=[offset, len(contents)], shape=[size], dtype="F32")
    body = json.dumps(hdr).encode()
    path = tmp_path / "example.safetensors"
    path.write_bytes(struct.pack("<Q", len(body)) + body + contents)
    assert len(vt_buffers(path, stats, False)) == 64
    stats["action"]["std"][1] = 2.
    with pytest.raises(ValueError, match="buffer_value"):
        vt_buffers(path, stats, False)
