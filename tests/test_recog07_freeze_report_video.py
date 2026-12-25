"""CPU synthetic archives only. All movies are inside pytest's own tmp_path."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recog07_freeze_report import publish_score
from recog07_freeze_report_archive import Key, MODES, OFFSETS, SHAPES, bytehash, filehash, validate_index
from recog07_freeze_report_video import Source, comparison, render, single, verify_video
from test_recog07_freeze_report_archive import accepted, add_model, build_archive


def fake(k, steps, seed):
    raw = {name: np.stack([np.full(shape, (i+seed+j, 77, 122), "u1") for i in range(steps+1)])
           for j, (name, shape) in enumerate(SHAPES.items())}
    hashes = {i: {name: bytehash(v[i]) for name, v in raw.items()} for i in range(steps+1)}
    return Source(k, steps, False, raw, hashes, "f"*64)


def test_layout_step_alignment_and_end_marker():
    keys = [Key(w, m, 9000) for w in OFFSETS for m in MODES]
    sources = [fake(k, 1 if i == 0 else 3, 30*i) for i, k in enumerate(keys)]
    grid1, grid3 = comparison(sources, 1), comparison(sources, 3)
    assert grid3.shape == (1080, 1920, 3)
    for n, src in enumerate(sources):
        r, c = divmod(n, 3)
        y, x = 74+r*500, 12+c*636
        for j, (a, b) in enumerate([(60, 30), (60, 320), (360, 30), (360, 180)]):
            assert grid3[y+a, x+b, 0] == min(3, src.steps)+30*n+j
    assert np.array_equal(grid1[74:562, 12:636], grid3[74:562, 12:636])
    assert not np.array_equal(grid1[74:562, 648:1272], grid3[74:562, 648:1272])
    img = single(sources[1], 2)
    for j, (x, y) in enumerate([(20, 128), (480, 128), (940, 128), (940, 406)]):
        name = list(SHAPES)[j]
        h, w, _ = SHAPES[name]
        np.testing.assert_array_equal(img[y:y+h, x:x+w], sources[1].views[name][2])


def test_identity_bound_and_full_decode(tmp_path):
    key = Key("R4", "vision", 9002)
    data = accepted()
    data["train"] = [add_model(tmp_path, key.model)]
    data["rollout"] = [build_archive(tmp_path, key)]
    index = validate_index(data)
    publish_score(tmp_path, key, index, "a"*64)
    one = render(tmp_path, index, key.scene, key=key)
    assert one["decoded_frames"] == 6 and one["fps"] == 20 and one["pts_checked"]
    assert filehash(tmp_path / one["path"]) == one["sha256"]
    with pytest.raises(ValueError, match="count"):
        verify_video(tmp_path / one["path"], 1280, 720, 5)
    with pytest.raises(ValueError, match="already published"):
        render(tmp_path, index, key.scene, key=key)
    with pytest.raises(ValueError, match="need all accepted"):
        render(tmp_path, index, key.scene)
    compare = render(tmp_path, index, key.scene, allow_gaps=True)
    assert compare["decoded_frames"] == 6 and compare["width"] == 1920
    assert sum(s["caveat"] == "NOT ACCEPTED" for s in compare["sources"]) == 5


def test_failed_source_cannot_be_silently_substituted():
    src = fake(Key("L16", "parallel", 9001), 2, 0)
    src.hashes[0].pop("agentview")
    assert "agentview" not in src.pixels(0)
    src.hashes[1]["wristview"] = "a"*64
    with pytest.raises(ValueError, match="wristview frame 1"):
        src.pixels(1)
