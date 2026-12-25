"""Pure scoring fixtures. These rows are unit-test values with no policy or encoder execution."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from s3_campaign_contract import MODES, SCENES
from s3_probe_report import inventory
from s3_probe_stats import action_row, direction, distribution, initial_steps, paired_index, summarize


def row(mode, scene, d, value):
    q0 = np.arange(1, 9, dtype=float) * .01
    block = np.tile(q0, (16, 1))
    block[7, 0] += .005
    block[7, 6] += value/1000
    block[7, 7] -= 4e-6
    block[15, 6] += .02
    rec = dict(mode=mode, scene=scene, draw=d, packet_sha256=str(scene),
               eps_sha256=f"{scene}_{d}", weights_sha256=mode, observation_sha256=str(scene),
               result_sha256="r", physical_sha256="u", prefix_sha256="p")
    return action_row(rec, q0, {"physical": block}), block, q0


def examples():
    return [row(m, s, d, (-5 if d < 4 else 0 if d < 8 else 3) if m == "query" and s == 8801 else 7)[0]
            for m in MODES for s in SCENES for d in range(32)]


def test_direction_boundaries():
    assert [direction(v) for v in (-1.00001, -1., 0., 1., 1.00001)] == [
        "orange", "undetermined", "undetermined", "undetermined", "green"]
    with pytest.raises(ValueError, match="nonfinite"):
        direction(float("nan"))


def test_signed_targets_and_one_based_indices():
    r, block, q0 = row("parallel", 8803, 0, -7)
    assert r["target_match_8"] == 1 and r["direction_16"] == "green"
    np.testing.assert_allclose([r["dj1_mrad_8"], r["dj7_mrad_8"], r["df1_um_8"], r["dj7_mrad_16"]],
                               [5, -7, -4, 20])
    steps = list(initial_steps(r, q0, {"physical": block}))
    assert [v["k"] for v in steps if v["in_prefix"]] == list(range(1, 9))
    assert steps[7]["dj7_mrad"] == r["dj7_mrad_8"] and steps[-1]["dj7_mrad"] == r["dj7_mrad_16"]


def test_denominators_and_paired_direction_changes():
    rows = examples()
    out = summarize(rows[::-1])
    assert len(out["initial_actions"]) == 15 and len(out["noise_summary"]) == 15
    assert len(out["noise_pairs"]) == 160 and len(out["noise_draws"]) == 480
    assert sorted(r["draws"] for r in out["noise_classes"]) == [64]*3 + [96]*3
    s, = [r for r in out["noise_summary"] if r["scene"] == 8801 and r["mode"] == "query"]
    assert s["orange_count"] == s["undetermined_count"] == 4 and s["green_count"] == 24
    assert s["target_rate"] == 4/32 and s["direction_pattern"] == "both_directions"
    assert s["draw0_direction"] == "orange" and s["tail16_green_count"] == 32
    c, = [r for r in out["noise_comparisons"] if r["scene"] == 8801 and
          (r["mode_a"], r["mode_b"]) == ("parallel", "query")]
    assert c["differing"] == 8 and c["opposite"] == c["one_undetermined"] == c["only_b_target"] == 4
    t = distribution([row("query", 8800, d, d+2)[0] for d in range(32)], 1)
    np.testing.assert_allclose([t["q1_mrad"], t["median_mrad"], t["q3_mrad"]], [9.75, 17.5, 25.25])
    assert t["direction_pattern"] == "all_opposite"


def test_unpaired_or_unfinished_rows_fail_closed(tmp_path):
    rows = examples()
    for bad in [rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]]:
        with pytest.raises(ValueError, match="key"):
            paired_index(bad)
    for field in ("packet_sha256", "eps_sha256", "choice", "direction_8", "target_match_8"):
        with pytest.raises(ValueError):
            paired_index([dict(rows[0], **{field: "bad"})] + rows[1:])
    assert len(inventory(tmp_path, ["vision0"])) == 5
    (tmp_path / "blocks/vision_8801_32").mkdir(parents=True)
    with pytest.raises(ValueError, match="unexpected"):
        inventory(tmp_path, ["vision0"])
