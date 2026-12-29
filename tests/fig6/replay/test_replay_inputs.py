"""Closed input universe and bytewise comparisons. All data created here are isolated unit fixtures."""
import numpy as np
import pytest

from scripts.fig6.replay import common, queue


def test_reference_sha_is_checked_before_parsing(tmp_path):
    with pytest.raises(ValueError, match="frozen Fig"):
        (tmp_path / "replay_jobs.csv").write_text("changed")
        common.frozen(tmp_path)


def test_identity_and_selection_order():
    job = dict(job_id="T_101_t52_NF_s1", archive_key="T_101", scene="9003", request_t="52",
               source_mode="NF", replay_mode="NF", role="self", train_seed="1", noise_id="0")
    source = common.identity(job)
    other = common.identity(dict(job, job_id="T_101_t52_V_s1", replay_mode="V", role="cross"))
    assert queue.ordered([other, source]) == [source, other]
    assert queue.source_id(other) == source["job_id"]
    for k, v in dict(request_t=72, train_seed=2, noise_id=1, role="cross", replay_mode="D").items():
        with pytest.raises(ValueError, match="identity"):
            common.identity(dict(job, **{k: v}))


def test_missing_touch_and_same_packet():
    packet = {name: np.zeros(shape, dtype=dtype) for name, (dtype, shape) in common.INPUTS.items()}
    packet["length"][()] = 31
    digests = {k: common.fingerprint(v) for k, v in packet.items()}
    assert set(common.packet_for("V", packet, digests)) == {"state", "rgb", "length"}
    assert set(common.packet_for("NF", packet, digests)) == set(packet)
    packet["touch"].flat[0] += 1
    with pytest.raises(ValueError, match="different source touch"):
        common.packet_for("NF", packet, digests)
    packet.pop("touch")
    with pytest.raises(ValueError, match="missing authentic touch"):
        common.packet_for("NF", packet, digests)
    packet["state"] = packet["state"].astype(np.float64)
    with pytest.raises(ValueError, match="dtype"):
        common.packet_for("V", packet, digests)


def test_never_compare_cross_prediction_with_a_different_run():
    reply = {k: np.zeros(shape, np.float32) for k, shape in common.OUTPUTS.items()}
    reply["gates"][..., :2] = -1
    other = dict(reply, gates=reply["gates"].copy(), target=reply["target"] + 1, noise=reply["noise"].copy())
    own = dict(role="self", replay_mode="V", source_mode="V")
    assert not common.compare(reply, other, own)["exact"]
    other["gates"][..., 1] = .5
    cross = dict(own, role="cross", source_mode="NF")
    assert common.compare(reply, other, cross) == dict(exact=True, max_abs={"noise": 0.}, reference="noise_only")
    other["noise"][0, 0] = -0.
    # Exact means byte identity, including signed zero.
    assert not common.compare(reply, other, cross)["exact"]
