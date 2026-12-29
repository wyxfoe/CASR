"""CPU socket framing and clean shutdown without creating any model processes."""
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from four_policy.sim import peer


def test_optional_controller_relay(monkeypatch):
    with TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as listener:
        root = Path(tmp).resolve()
        path = root / "p"
        if len(bytes(path)) >= 108:
            pytest.skip("temporary UNIX socket path is too long")
        listener.bind(str(path))
        listener.listen(1)
        listener.settimeout(2)
        monkeypatch.setenv("CASR_SIM_PEER", str(path))
        with pytest.raises(ValueError):
            peer.external_peer(root / "elsewhere")
        link = root / "link"
        link.symlink_to(path)
        monkeypatch.setenv("CASR_SIM_PEER", str(link))
        with pytest.raises(ValueError):
            peer.external_peer(root)
        monkeypatch.setenv("CASR_SIM_PEER", str(path))
        recv = peer.receive
        connected = []

        def handshake(sock):
            other, _ = listener.accept()
            connected.append(other)
            other.settimeout(2)
            peer.send(other, ready=np.int64(1))
            return recv(sock)

        monkeypatch.setattr(peer, "receive", handshake)
        with peer.local_worker(SimpleNamespace(root=root)) as endpoint:
            peer.send(endpoint, marker=np.int64(321))
        with connected.pop() as other:
            assert int(recv(other)["marker"]) == 321
            assert recv(other) == {}
            assert other.recv(1) == b""


def test_reject_missing_peer(monkeypatch, tmp_path):
    monkeypatch.setenv("CASR_SIM_PEER", str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        with peer.local_worker(SimpleNamespace(root=tmp_path)):
            pytest.fail("failed relay must not fall back")
