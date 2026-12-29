import pytest

from four_policy.audit.common import U
from four_policy.audit.media import crosscheck


def test_both_media_generations_and_conflicting_fields():
    ids = dict(scene=8800, train_seed=1)
    status = dict(success=False, reason="step_limit", steps=300, choice="rough", goal="orange")
    hashes = dict(receipt_sha256="a"*64, native_sha256="b"*64)
    raw = dict(**status, **hashes, trajectory_sha256="c"*64, reset_sha256="d"*64, frames=301,
               requests=38, requests_checked=38, noise_seed0="N/A", target_lift_i="N/A",
               prefix_start=0, prefix_length=8)
    score = dict(episode=dict(**ids, **status), official_valid=True, **hashes,
                 checks=dict(verified_input_packets=38, pixels_verified=True))
    summary = dict(**ids, **status, **hashes, trajectory_sha256=raw["trajectory_sha256"], frames=301,
                   official_valid=True, archive_complete=True, decoded_frames=301, requests=38)
    crosscheck(summary, score, U, ids, raw)
    summary.update(video_decodable=True, noise_seed0=None, reset_sha256=raw["reset_sha256"])
    crosscheck(summary, score, U, ids, raw)
    for change in (dict(video_decodable=False), dict(reset_sha256="e"*64), dict(decoded_frames=300)):
        with pytest.raises(ValueError):
            crosscheck(dict(summary, **change), score, U, ids, raw)
