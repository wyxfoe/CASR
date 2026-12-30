"""Exercise the supplement in fresh module namespaces; no persistent registry changes."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("case", ["legacy", "pack", "sensors", "bank", "labels", "model", "flow"])
def test_direct_contract(case, tmp_path):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", TMPDIR=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "scripts"), env.get("PYTHONPATH", "")])
    env.pop("CASR_DIRECT_TEMPORAL", None)
    if case != "legacy":
        env["CASR_DIRECT_TEMPORAL"] = "1"
    subprocess.run([sys.executable, str(Path(__file__).with_name("contract_cases.py")), case],
                   cwd=ROOT, env=env, check=True)
