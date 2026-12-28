"""Position evidence must come from the actual past index set, never a dense substitute."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from adaptive_tac_archive import indices
from adaptive_tac_visibility import opportunities


@pytest.mark.parametrize("mode", ["Full", "NH"])
def test_sparse_and_current_only_history(mode):
    requests = {t: indices(t, mode) for t in range(0, 17, 4)}
    positions = np.zeros((17, 3))
    positions[3, 0] = .025
    inspected = set()

    def measured(t):
        inspected.add(t)
        return {2: 1, 3: 1, 8: -1, 12: 1}.get(t, 0)

    result = opportunities(requests, 12, measured, positions, 8)
    early = result["before_selection"]
    assert result["at_selection"]["t"] == 12
    assert early["requests"] == 3 and early["uncertain_t"] == [8]
    assert early["rows"][0]["history_supplies_position"] is None
    assert 2 not in inspected and 16 not in inspected
    if mode == "Full":
        assert early["supported_t"] == [4]
        assert early["rows"][1]["visible_past"] == [3]
        assert early["rows"][1]["displacement_mm"] == [25.]
        assert early["rows"][1]["at_or_after_read"] is False
    else:
        assert early["supported_t"] == [] and early["with_past"] == 0


def test_no_selection_unknown_and_boundary():
    requests = {t: indices(t, "Full") for t in (0, 4)}
    assert opportunities(requests, None, None, None, None)["before_selection"] is None
    result = opportunities(requests, 4, lambda i: -1 if i == 3 else 0, None, None)
    assert result["at_selection"]["history_supplies_position"] is None
    assert result["at_selection"]["unknown_past"] == [3]
    with pytest.raises(ValueError):
        opportunities(requests, 8, None, None, None)
