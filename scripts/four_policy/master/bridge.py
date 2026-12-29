"""Single-use Unix stream endpoints for a leased model and renderer.

Join the two relay commands using scripts/casr_stdio.py and the two existing
authenticated SSH clients. No TCP listener, automatic reconnect or extra draw.
"""
import argparse
import contextlib
import os
from pathlib import Path
import re
import select
import socket
from .plan import require, T, U


@contextlib.contextmanager
def endpoint(root, session, listen):
    require(root.resolve() == root and root.name.startswith("four_policy_"), "root")
    require(re.fullmatch("[a-z0-9_]{1,16}", session), "session")
    path = root/"tmp"/(session+".sock")
    require(len(os.fsencode(path)) < 108 and path.resolve() == path, "socket path")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        if not listen:
            s.settimeout(900)
            s.connect(str(path))
            yield s
            return
        s.bind(str(path))
        try:
            path.chmod(0o600)
            s.listen(1)
            s.settimeout(600)
            client, _ = s.accept()
            with client:
                client.settimeout(1200)
                yield client
        finally:
            path.unlink(missing_ok=True)


def relay(s, read_fd=0, write_fd=1):
    """One direction at a time for the request/response protocol, with backpressure."""
    while True:
        ready, _, _ = select.select([s, read_fd], [], [], 1200)
        if not ready:
            raise TimeoutError("idle transport")
        if s in ready:
            buf = memoryview(s.recv(256*1024))
            if not buf:
                return
            while buf:
                n = os.write(write_fd, buf)
                if n <= 0:
                    raise EOFError("closed transport")
                buf = buf[n:]
        if read_fd in ready:
            data = os.read(read_fd, 256*1024)
            if not data:
                return
            s.sendall(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("model", "upstream", "downstream"))
    p.add_argument("root", type=Path)
    p.add_argument("session")
    p.add_argument("task", choices=(U, T))
    args = p.parse_args()
    if args.role == "model":
        require(os.environ.get("CASR_RUN") == str(args.root) and os.environ.get("CASR_LEASE"),
                "missing model lease")
        from four_policy.sim.peer import serve
        args.cache = Path(os.environ["CASR_BASE"])/"vt_baselines_20261228_173154/uni/cache"
    with endpoint(args.root, args.session, args.role != "upstream") as s:
        if args.role == "model":
            serve(args, s)
        else:
            relay(s)


if __name__ == "__main__":
    main()
