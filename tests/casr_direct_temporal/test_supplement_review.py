"""Controller audit contracts. No stage scores or trial records are fabricated here."""
from pathlib import Path

import numpy as np
import pytest

from scripts.casr_direct_temporal.crosscheck import contrast_arms, limits, seed_filter
from scripts.casr_direct_temporal.evidence import sums
from scripts.casr_direct_temporal.native import histories


def test_past_cannot_leak_and_touch_cannot_be_truncated():
    for t in range(0, 552, 4):
        current, short = (histories(m, t) for m in ("D_CUR","D_SHORT"))
        assert current["wire_rgb_indices"] == [t]
        assert current["history_source_indices"] == [t]*4
        assert current["rgb_indices"] == [t]*17
        assert short["wire_rgb_indices"] == [max(0,t-d) for d in range(16,-1,-1)]
        assert short["history_source_indices"] == short["wire_rgb_indices"][:-1]
        assert short["touch_indices"] == current["touch_indices"] == [max(0,t-d) for d in range(31,-1,-1)]
        assert current["length"] == short["length"] == min(31,t)
        assert short["current_indices"] == current["current_indices"] == [t]*4
    for mode,t in (("D",0),("D_SPAVG",4),("D_CUR",3),("D_SHORT",-4)):
        with pytest.raises(ValueError):
            histories(mode,t)


def test_interaction_order_and_units():
    assert contrast_arms("I_sampling") == ("NF_SHORT","NF","D_SHORT","D")
    assert contrast_arms("I_short") == ("NF_SHORT","NF_CUR","D_SHORT","D_CUR")
    assert contrast_arms("I_long") == ("NF","NF_CUR","D","D_CUR")
    assert contrast_arms("current_minus_long_D") == ("D_CUR","D")
    assert contrast_arms("G_long_D") == ("D","D_CUR")
    np.testing.assert_array_equal(np.stack([seed_filter(str(s)) for s in range(3)]).sum(0),seed_filter("all"))


def test_missing_clusters_and_fractional_order_statistics():
    x = np.array([np.nan,1.,2.,3.,4.,5.])
    assert limits(x,0)==limits(x,1)==(None,None,0)
    assert limits(x,2)[2]==5
    np.testing.assert_allclose(limits(x,2)[:2], np.nanquantile(x,[.025,.975]))


def test_reject_duplicate_storage_rows(tmp_path: Path):
    file = tmp_path/"hashes"
    one = "a"*64+"  evidence/file\n"
    file.write_text(one)
    assert sums(file) == {"evidence/file":"a"*64}
    file.write_text(one*2)
    with pytest.raises(ValueError):
        sums(file)
