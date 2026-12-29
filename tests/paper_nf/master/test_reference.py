"""CPU regression tests of paper NF display and the reproduction boundary."""
from itertools import product
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from paper_nf.master import reference, reproduce


def test_refuse_private_integration_snapshot(tmp_path):
    (tmp_path/"manifest.json").write_text(json.dumps({"status": "partial_audit_only"}))
    with pytest.raises(ValueError, match="terminal"):
        reference.render(tmp_path)


def test_yes_no_unknown_are_distinct():
    for trial in product("01", repeat=3):
        item = dict(zip(("success_s0", "success_s1", "success_s2"), trial))
        item.update(success_num=str(trial.count("1")), success_den="3")
        assert reference.score(item) == "".join(trial)
    item.update(success_num="0", success_den="1", success_s0="0", success_s1="N/A", success_s2="N/A")
    assert reference.score(item) == "0··"
    with pytest.raises(ValueError, match="seed"):
        reference.score(dict(item, success_s2="0"))
    assert reference.stage(dict(num="0", den="0", unknown="0")) == "N/A"
    assert reference.stage(dict(num="0", den="4", unknown="1")) == "0/4 (1 未知)"
    assert reference.stage(dict(num="0", den="0", unknown="2")) == "N/A (2 未知)"


def test_tactile_seed_zero_requires_other_results_separate():
    assert reference.ratio(None) == "N/A"
    assert reference.ratio(dict(success_den="5", success_num="5")) == "5/5"
    assert reference.ratio(dict(success_den="5", success_num="0")) == "0/5"
    assert reference.ratio(dict(success_den="0", success_num="0")) == "N/A"
    with pytest.raises(ValueError, match="coverage"):
        list(reference.main_section([dict(queue="U1", mode="ACT-Tactile", seed="0")]))


def test_only_public_sources(tmp_path):
    private = tmp_path/"other"
    private.write_text("private")
    public = tmp_path/"public"
    public.mkdir()
    (public/"outside").symlink_to(private)
    (public/"listed.csv").write_text("ok")
    for s in ("../other", "outside", str(private.resolve()), "absent.csv"):
        with pytest.raises(ValueError, match="bad source"):
            reproduce.checked_child(public, s)
    assert reproduce.checked_child(public, "listed.csv") == public/"listed.csv"


def test_reproduction_compares_every_byte_and_file(tmp_path):
    a, b = tmp_path/"archive", tmp_path/"new"
    for path in (a, b):
        path.mkdir()
        (path/"values.csv").write_bytes(b"metric\n1\n")
    assert reproduce.compare(a, b) == 1
    (b/"values.csv").write_bytes(b"metric\n1.0\n")
    with pytest.raises(ValueError, match="mismatch"):
        reproduce.compare(a, b)
    (b/"unlisted").write_bytes(b"")
    with pytest.raises(ValueError, match="membership"):
        reproduce.compare(a, b)
