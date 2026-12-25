from io import BytesIO
import numpy as np
import pytest
from PIL import Image

from scripts.timeline_fr3_archive import atomic, check_slice, grid, images, policy_image
from scripts.timeline_fr3_events import changes, confirmed, select
from scripts.timeline_fr3_sensors import tactile_score


def fixture():
    n = 85
    row = dict(episode="example", split="train", start=100, stop=100+n, stand_release=100+n-12,
               reason="included")
    d = dict(source_timestamp=np.arange(n) / 30, state=np.zeros((n, 8)), action=np.zeros((n, 8)),
             pose=np.tile([.63, 0, .42, 0, 0, 0], (n, 1)), left=np.zeros(n), right=np.zeros(n),
             tactile_left=np.arange(n) // 3, tactile_right=np.arange(n) // 3)
    d["left"][36:46] = d["right"][36:46] = 2.
    d["state"][:36, 7] = .3
    d["action"][:47, 7] = .4
    return row, d


def test_strict_no_cross_or_clamp():
    row, _ = fixture()
    assert grid(100, 185) == [135, 143, 151, 159, 167]
    for lo, hi in [(99, 100), (100, 186), (101, 100), (185, 185)]:
        with pytest.raises(ValueError, match="crossing"):
            images(None, row, lo, hi, "cam_front")
    check_slice(100, 185, 100, 185)
    assert grid(104, 152) == [135]
    assert grid(104, 151) == []


def test_repeated_jpegs_delay_confirmation():
    row, d = fixture()
    assert confirmed(d, 36, 39)[0] is None
    assert confirmed(d, 36, 46)[0] == 39
    assert confirmed(d, 36, 46, 3)[0] == 42
    d["tactile_left"][:] = 0
    assert not changes(row, d)[0]
    d["tactile_left"] = np.arange(85)
    d["source_timestamp"][39:] += .11
    assert not changes(row, d)[0]


def test_first_readable_decision_locked():
    row, d = fixture()
    e = changes(row, d)[0][0]
    assert (e["onset"], e["confirm"], e["t"], e["next_command"]) == (136, 139, 143, 147)
    assert e["qualified"] and e["adjustable_until"] == 146
    # A later useful opportunity must not move an early negative result.
    d["action"][:64, 7] = .4
    e = changes(row, d)[0][0]
    assert e["t"] == 143 and not e["qualified"] and e["last_adjustable_t"] == 159
    d["right"][:] = 0
    assert not changes(row, d)[0]
    empty = []
    assert select(row, empty)["primary"] == 1 and len(empty) == 1


def test_red_channel_and_causal_change():
    rng = np.random.default_rng(2)
    raw = np.zeros((700, 400, 3), dtype="u1")
    raw[:, :, 0] = 70
    jpeg = []
    for _ in range(2):
        buf = BytesIO()
        Image.fromarray(raw).save(buf, format="JPEG")
        jpeg.append(buf.getvalue())
        raw[:, :, 0] = rng.integers(0, 256, (700, 400))
    assert policy_image(jpeg[0], True).shape == (224, 128)
    assert abs(policy_image(jpeg[0], True).mean() - 70) <= 2
    score = tactile_score([jpeg[0]] * 9 + [jpeg[1]] * 4)
    assert np.isnan(score[:8]).all() and score[8] == 0 and score[9] > 0


def test_atomic_refusal(tmp_path):
    out = tmp_path / "seal"
    atomic(out, lambda f: f.write(b"first"))
    with pytest.raises(FileExistsError):
        atomic(out, lambda f: f.write(b"second"))
    assert out.read_bytes() == b"first"
