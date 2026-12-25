"""Launcher integrity checks use just bytes. Never launch a link, simulator or worker."""
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import recog07_freeze_dispatch_link as link


def test_only_python_entry_is_replaced():
    source = (SCRIPTS / "recog07_freeze_rollout.sh").read_bytes()
    launch = link.adapt(source)
    assert launch.startswith(source[:source.rindex(b'exec "$py"')])
    assert launch.count(b'exec "$py"') == 1
    assert launch.endswith(b'exec "$py" -u "$link" sim "$@"\n')
    assert b'CASR_LINK_SHA256' in launch


def test_no_unverified_launch(tmp_path):
    source = (SCRIPTS / "recog07_freeze_rollout.sh").read_bytes()
    with pytest.raises(ValueError, match="attested"):
        link.adapt(b'# edited\n' + source)
    with pytest.raises(ValueError, match="revision"):
        link.bundle(tmp_path, "../outside")
    assert not list(tmp_path.iterdir())
