"""Keep opt-in imports out of every frozen baseline's pytest process."""
import os
from pathlib import Path
import subprocess
import sys


def test_direct_rollout_in_fresh_interpreter(tmp_path):
    env = dict(os.environ, CASR_DIRECT_TEMPORAL="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    module = Path(__file__).resolve().with_name("cpu_checks.py")
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs",
               "--basetemp", str(tmp_path / "batch"), str(module)]
    result = subprocess.run(command, env=env, cwd=module.parents[3], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=180)
    assert result.returncode == 0, result.stdout
    print(result.stdout)
