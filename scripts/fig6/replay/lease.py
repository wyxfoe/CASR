"""One explicitly allocated H200, using the same nonblocking UUID lock as adaptive_lease.sh."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from scripts.adaptive_plan import require
from .common import ENVIRONMENT, cpu_only

GPU = re.compile(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
PROBE_REV = "fabd1dffb5eb65a87aef4e0348f92f01a8cfee93"
PROBE_PACKAGE = "07f5f304187abeb6c17ceeaba4ef8ef86d3a69bfef078a9298d17662bc91b119"


def card_hash(uuid):
    return hashlib.sha256(uuid.encode("ascii")).hexdigest()


def grant_ok(grant, ledger_digest):
    """The operator must obtain the assignment from the site's scheduler first."""
    require(grant["purpose"] == "fig6" and grant["ledger_sha256"] == ledger_digest and
            grant["allocation_id"].strip() and grant["exclusive"] is True and
            grant["hostname"] == socket.gethostname() and
            re.fullmatch(r"[A-Za-z0-9_.-]+", grant["hostname"]) and
            "l20" not in grant["hostname"].lower() and
            grant["device"] == ENVIRONMENT["device"] and GPU.fullmatch(grant["uuid"]) and
            grant["expires_epoch"] > time.time(), "invalid or expired H200 allocation")


def assert_host(uuid, directory=Path("/proc/driver/nvidia/gpus")):
    """Reject mixed nodes and wrong UUIDs before a device or utilization query."""
    devices = set()
    for path in directory.glob("*/information"):
        fields = {k.strip(): v.strip() for k, v in
                  (line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)}
        require(fields["Model"] == ENVIRONMENT["device"] and GPU.fullmatch(fields["GPU UUID"]),
                "only H200 nodes are eligible")
        devices.add(fields["GPU UUID"])
    require(uuid in devices, "assigned H200 absent")


def probe6_card(base):
    """The old probe was leased under the paper job, which loaded the older deployment."""
    old = base / "paper_nf_20261229_210100/control/leases/probe6"
    rev, digest, uuid = (old / "identity").read_text().split()
    require(rev == PROBE_REV and digest == PROBE_PACKAGE and GPU.fullmatch(uuid)
            and (old / "exitcode").read_text().strip() == "0", "unverified historical probe6 lease")
    return card_hash(uuid)


@contextmanager
def lock(path):
    """Closing this descriptor releases this process's lock. Keep the file in place."""
    with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW, 0o600), "ab") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield f.fileno()


def lock_path(base, grant):
    return base / "campaign_locks" / (grant["hostname"] + "_" + grant["uuid"] + ".lock")


def idle(uuid):
    def query(flag):
        return subprocess.check_output(["nvidia-smi", "-i", uuid, flag, "--format=csv,noheader,nounits"],
                                       text=True, timeout=15).strip()

    observed, model, used = (field.strip() for field in query("--query-gpu=uuid,name,memory.used").split(","))
    require(observed == uuid and model == ENVIRONMENT["device"] and 0 <= int(used) < 1000 and
            not query("--query-compute-apps=pid"), "assigned H200 busy or unidentified")
    return int(used)


@contextmanager
def reserve(base, grant, digest):
    cpu_only()
    grant_ok(grant, digest)
    assert_host(grant["uuid"])
    path = lock_path(base, grant)
    require(path.parent.is_dir() and not path.parent.is_symlink(), "missing campaign lock directory")
    with lock(path) as fd:
        used = idle(grant["uuid"])
        grant_ok(grant, digest)
        yield fd, used


def verify_inherited_lock(base, grant, fd):
    require(os.path.samestat(os.fstat(fd), lock_path(base, grant).stat()) and
            os.environ["CUDA_VISIBLE_DEVICES"] == grant["uuid"], "not the assigned H200 descriptor")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert_host(grant["uuid"])
