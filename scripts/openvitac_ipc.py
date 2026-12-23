"""Wait for the same physical sensor sample when the IPC watchdog is too short.

Only the parent process wall-clock deadline is extended. Never re-issue a
sample, skip a tick, return a stale value, or change the scene or worker.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch


def guarded(exchange, record):
    def wait_for_state(self, *args, **kwargs):
        cfg = self.cfg
        if cfg.sync.state_timeout_ms != 20.:
            raise ValueError("unexpected native IPC timeout")
        self.cfg = replace(cfg, sync=replace(cfg.sync, state_timeout_ms=1000.))
        start = time.monotonic()
        try:
            return exchange(self, *args, **kwargs)
        finally:
            self.cfg = cfg
            dt = (time.monotonic()-start)*1000
            record["calls"] += 1
            record["above_20_ms"] += int(dt > 20)
            record["max_ms"] = max(record["max_ms"], dt)
    return wait_for_state


def main():
    from openvitac_tactile.client import TactileRuntime
    def arg(key):
        return sys.argv[sys.argv.index(key)+1]
    if arg("--task") != "hardness_classification":
        raise ValueError("only the documented Hardness IPC recovery is supported")
    project = Path(__file__).parent
    output = Path(arg("--out"))/arg("--task")/arg("--group")
    output.mkdir(parents=True, exist_ok=True)
    def rows():
        return {f.name for f in output.glob("[0-9]*_*.json")}
    initial = rows()
    info = dict(calls=0, above_20_ms=0, max_ms=0., original_ms=20., wait_ms=1000.,
                wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    entry = project / "eval_openvitac_native.py"
    with patch.object(TactileRuntime, "exchange", guarded(TactileRuntime.exchange, info)):
        try:
            runpy.run_path(str(entry), run_name="__main__")
        finally:
            info.update(published=sorted(rows()-initial))
            path = output / f"ipc_{time.time_ns()}.json"
            with path.open("x") as f:
                json.dump(info, f, indent=2)
            print("IPC", info, flush=True)


if __name__ == "__main__":
    main()
