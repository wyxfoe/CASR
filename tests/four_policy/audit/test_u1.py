import numpy as np
import pytest

from four_policy.audit.u1 import VIEWS, array_sha, encoder


def test_u1_archived_uint8_encoder_responses_and_finger_scale():
    rgb = np.arange(2*4*2*2*3, dtype=np.uint8).reshape(2, 4, 2, 2, 3)
    state = np.ones((2, 8), np.float32)
    state[:, 7] = .04
    images = np.moveaxis(rgb, -1, 2).astype("f")/255
    stat = dict(mean=[0], std=[1])
    stats = {"observation.images."+name: stat for name in VIEWS}
    stats["observation.state"] = stat
    packet = dict(images=rgb, raw=state, normalized_state=np.ones_like(state), normalized_touch=images[:, 2:],
                  normalized_sha=np.frombuffer(bytes.fromhex(array_sha(images)), dtype="u1"),
                  lut=np.broadcast_to(np.arange(256, dtype="f")/255, (2, 4, 3, 256)))
    assert encoder(packet, state, rgb, stats) == array_sha(images)
    with pytest.raises(ValueError, match="frame"):
        encoder(packet, state, rgb[::-1], stats)
    with pytest.raises(ValueError, match="finger"):
        encoder(dict(packet, normalized_state=state), state, rgb, stats)
