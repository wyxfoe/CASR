"""Entry guards for one opt-in Direct temporal study. No device or queue acquisition."""
from __future__ import annotations

import os
from pathlib import Path
import re

from adaptive_plan import TM, read, require

MODES = ("D_SHORT", "D_CUR")


def active(run):
    """Fail closed on an invocation for the other study, even before loading sensors."""
    opt = os.environ.get("CASR_DIRECT_TEMPORAL") == "1"
    direct = bool(re.fullmatch(r"table3_direct_temporal_\d{8}_\d{6}", Path(run).name))
    require(direct == opt, "run and CASR_DIRECT_TEMPORAL opt-in disagree")
    return direct


def execution(run, task):
    """Bind to the source, process lease and signed supplement. Master owns locks."""
    from scripts.casr_st.spec import PARENT, SAMPLING
    require(active(run) and task == TM and os.environ["CASR_RUN"] == str(run)
            and PARENT == {m: "D" for m in MODES}
            and SAMPLING == {"D_SHORT": "short", "D_CUR": "current"}, "wrong execution contract")
    lease = Path(os.environ["CASR_LEASE"])
    rev, pkg, gpu = [os.environ[k] for k in ("CASR_GIT_REVISION", "CASR_PACKAGE_SHA256", "CASR_GPU_UUID")]
    require(lease.parent == run/"control/leases" and gpu.startswith("GPU-")
            and os.environ.get("CUDA_VISIBLE_DEVICES") == gpu
            and (lease/"identity").read_text().split() == [rev, pkg, gpu]
            and not (lease/"exitcode").exists(), "invalid UUID lease")
    protocol = read(run/"control/protocol.json")
    require(protocol["run_id"] == run.name and protocol["training_revision"] == rev
            and protocol["source_manifest"] == pkg, "different frozen source")
    return lease
