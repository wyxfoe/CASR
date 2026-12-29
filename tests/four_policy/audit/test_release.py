import pytest

from four_policy.audit.__main__ import rebuild
from four_policy.audit.release import inspect, verify


def test_repeatable_directory_and_checksum_guard(tmp_path):
    a, b = tmp_path/"a", tmp_path/"b"
    rebuild(a)
    rebuild(b)
    result = verify(a, against=b)
    assert result["compared_rebuilds"] and result["episodes"] == 220
    with pytest.raises(ValueError, match="separate"):
        verify(a, against=a)
    (b/"sim_main.tex").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        verify(a, against=b)


def test_relative_sources_and_private_fields(tmp_path):
    f = tmp_path/"public.csv"
    f.write_text("method,source\nCASR,adaptive_example/data/fr3_demo.csv\n")
    inspect(f, set())
    with pytest.raises(ValueError, match="unsafe"):
        inspect(f, {"adaptive_example"})
    for data in ("method,source\nVision,/private/a\n", "method,weight_path\nVision,N/A\n",
                 "method,source\nOther,N/A\n"):
        f.write_text(data)
        with pytest.raises(ValueError):
            inspect(f, set())
