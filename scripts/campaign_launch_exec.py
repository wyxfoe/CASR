"""Verify the visible CUDA device in the job PID, then exec its pinned entry point."""
import ctypes
import datetime
import json
import os
from pathlib import Path
import socket
import sys
import uuid


def device_uuid():
    driver = ctypes.CDLL("libcuda.so.1")

    def call(name, *args):
        code = getattr(driver, name)(*args)
        if code:
            raise RuntimeError(f"{name}: CUDA error {code}")

    count, device = ctypes.c_int(), ctypes.c_int()
    buf = (ctypes.c_ubyte * 16)()
    call("cuInit", 0)
    call("cuDeviceGetCount", ctypes.byref(count))
    if count.value != 1:
        raise RuntimeError(f"expected 1 visible device, got {count.value}")
    call("cuDeviceGet", ctypes.byref(device), 0)
    call("cuDeviceGetUuid", ctypes.byref(buf), device)
    return "GPU-" + str(uuid.UUID(bytes=bytes(buf)))


if __name__ == "__main__":
    receipt, expected, *cmd = sys.argv[1:]
    if device_uuid() != expected:
        raise RuntimeError("CUDA UUID mismatch")
    with Path(receipt).open("x") as f:
        json.dump(dict(pid=os.getpid(), host=socket.gethostname(), uuid=expected,
                       start=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       argv=cmd, rev=os.environ["CASR_GIT_REVISION"],
                       visible=os.environ["CUDA_VISIBLE_DEVICES"]), f, indent=2)
    os.execv(cmd[0], cmd)
