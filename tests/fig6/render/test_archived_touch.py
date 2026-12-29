"""A future restoration of a Vision recording must use that recording's own finger data."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.fig6.render import build, protocol as p


def test_v_touch_is_checked_when_present(tmp_path):
    clock = 48
    tr = dict(source_mode="V", source_checkpoint_sha256="frozen", scene="1", train_seed="2")
    arrays = dict(state=np.ones(9, dtype=np.float32), length=np.int64(31),
                  target=np.ones((16, 8), dtype=np.float32), noise=np.ones((16, 8), dtype=np.float32),
                  gates=np.tile(np.array([-1., -1., .33], dtype=np.float32), (20, 16, 1)),
                  touch=np.ones((32, 2, 28, 16), dtype=np.uint8))
    receipt = dict(mode="V", checkpoint_sha256="frozen", t=clock, length=31, executed=4,
                   history_source_indices=p.history(clock), current_indices=[clock] * 4,
                   revision=build.DEPLOYMENT, scene=1, train_seed=2,
                   input_sha256={k: p.fingerprint(arrays[k]) for k in ("state", "length", "touch")})
    replies = {}
    for k in ("noise", "gates", "target"):
        field = "prediction" if k == "target" else k
        receipt[field + "_sha256"] = p.fingerprint(arrays[k])
        replies[k] = arrays[k][None]

    def read():
        f = tmp_path / "t048.npz"
        np.savez(f, **arrays)
        return build.request(tmp_path, {"files": {f.name: p.sha(f)}}, tr, clock, {clock: (0, receipt)}, replies)

    assert "touch" in read()
    arrays["touch"][7, 1, 3, 4] += 1
    with pytest.raises(ValueError, match="hash differs touch"):
        read()
    del arrays["touch"]
    assert "touch" not in read()
