"""Read one controller-packed Recog sensor archive without extracting into its episode."""
from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from four_policy.sim.contract import RECOG
from recog07_freeze_rollout_io import MAX_STEPS, SHAPES
from tacmind_rollout import read, require


def unpack(stream, root, count):
    """Only regular files with the four exact names and expected byte counts can be created."""
    expected = {f"raw/{key}.rgb": count*math.prod(shape) for key, shape in SHAPES.items()}
    (root / "raw").mkdir()
    with tarfile.open(mode="r|", fileobj=stream) as archive:
        for member in archive:
            require(member.isfile() and member.name in expected and member.size == expected.pop(member.name),
                    "unexpected packed member, duplicate or size")
            with archive.extractfile(member) as source, (root / member.name).open("xb") as out:
                shutil.copyfileobj(source, out, length=1 << 20)
    require(not expected, "missing packed sensors")
    # Drain normal tar padding and let the decoder finish checking the compressed stream.
    while chunk := stream.read(1 << 20):
        require(not any(chunk), "trailing packed data")


@contextmanager
def packed_pixels(episode, source):
    receipt = read(episode / "completed.json")
    n = receipt["steps"]
    require(receipt["task"] == RECOG and type(n) is int and 0 < n <= MAX_STEPS
            and not os.path.lexists(episode / "raw"), "use --packed only for a packed Recog copy")
    archive = Path(source).resolve(strict=True)
    scratch = Path(tempfile.gettempdir()).resolve()
    require(archive.is_file() and not scratch.is_relative_to(episode), "invalid packed source or TMPDIR")
    with tempfile.TemporaryDirectory(prefix="recog-audit-", dir=scratch) as temp:
        root = Path(temp)
        with subprocess.Popen(["zstd", "-dqc", str(archive)], stdout=subprocess.PIPE) as process:
            with process.stdout as stream:
                unpack(stream, root, n+1)
            require(process.wait() == 0, "corrupt packed sensor archive")
        # The caller merges hashes of these four streams into the signed original inventory.
        yield root
