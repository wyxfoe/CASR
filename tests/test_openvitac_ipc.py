from dataclasses import dataclass
from types import SimpleNamespace
import pytest

from scripts.openvitac_ipc import guarded


@dataclass(frozen=True)
class Sync:
    state_timeout_ms: float = 20.
    max_lag_steps: int = 2
    max_stale_frames: int = 0
    mode: str = "bounded_lag"


@dataclass(frozen=True)
class Config:
    sync: Sync = Sync()


@pytest.mark.parametrize("fail", [True,False])
def test_ipc_wait_preserves_single_exchange_and_restores_config(fail):
    cfg = Config()
    runtime, token, calls = SimpleNamespace(cfg=cfg), object(), []
    stats = dict(calls=0, above_20_ms=0, max_ms=0.)
    def native(self, sample, wait):
        calls.append((sample,wait))
        assert self.cfg.sync == Sync(state_timeout_ms=1000.)
        if fail:
            raise TimeoutError
        return sample
    f = guarded(native,stats)
    if fail:
        with pytest.raises(TimeoutError):
            f(runtime,token,wait=True)
    else:
        assert f(runtime,token,wait=True) is token
    assert runtime.cfg is cfg and calls == [(token,True)] and stats["calls"] == 1
