"""An isolated CPU check of the opt-in packet, lease and worker guards."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

import adaptive_infer as rpc
import adaptive_sensors as sensors
from scripts.casr_direct_temporal.engine import active, execution
from scripts.casr_direct_temporal.engine.replay import wire_inputs
from scripts.casr_st.spec import SAMPLING


def lease_case(folder):
    run = folder/"table3_direct_temporal_20000101_000000"
    lease = run/"control/leases/key"
    lease.mkdir(parents=True)
    (lease/"identity").write_text("rev pkg GPU-abc")
    (run/"control/protocol.json").write_text(json.dumps({
        "run_id": run.name, "training_revision": "rev", "source_manifest": "pkg"}))
    options = dict(CASR_RUN=str(run), CASR_LEASE=str(lease), CASR_GPU_UUID="GPU-abc",
                   CASR_GIT_REVISION="rev", CASR_PACKAGE_SHA256="pkg")
    with patch.dict(os.environ, options):
        # The process remains CPU-only; a lease never suffices without the device binding.
        with pytest.raises(ValueError, match="UUID"):
            execution(run, "recog07")
        with pytest.raises(ValueError, match="opt-in"):
            active(folder/"st44_45_20000101_000000")
        with pytest.raises(ValueError, match="contract"):
            execution(run, "univtac_grasp_classify")


def packets(mode):
    frames = [(np.full(9, i, np.float32), np.full((2, 256, 256, 3), i, np.uint8),
               np.full((2, 28, 16), i, np.uint8)) for i in range(53)]
    tapes = [(1201007, t, sensors.pack_history(frames[max(0, t-31):t+1],
                                               visual_sampling=SAMPLING[mode])) for t in (0, 4, 52)]
    result = wire_inputs(tapes, mode)
    np.testing.assert_array_equal(result["length"], [0, 4, 31])
    np.testing.assert_array_equal(result["touch"][2, :, 0, 0, 0], np.arange(21, 53))
    np.testing.assert_array_equal(result["rgb"][2, :, 0, 0, 0, 0],
                                  [52]*17 if mode == "D_CUR" else np.arange(36, 53))
    return tapes[-1][-1]


def worker_case():
    worker = object.__new__(rpc.Worker)
    worker.mode = "D_CUR"
    worker.task = "recog07"
    worker.device = torch.device("cpu")
    worker.vm = worker.net = worker.rest = worker.scale = None
    worker.model = worker.norm = None
    packet = packets("D_CUR")
    packets("D_SHORT")

    class OnlyCurrent:
        def __getitem__(self, index):
            assert index == slice(-1, None)
            return np.full((1, 2, 256, 256, 3), 52, np.uint8)

    packet["rgb"] = OnlyCurrent()

    def check_input(*args, mode):
        rgb, touch, length = args[-3:]
        assert mode == "D_CUR" and rgb.shape == (1, 17, 2, 256, 256, 3)
        assert rgb.min() == rgb.max() == 52 and int(length.item()) == 31
        assert touch.shape == (1, 32, 2, 28, 16)
        return {}

    def stub(_model, _norm, _features, _state, eps, observe):
        gate = torch.ones(1, 16, 1)
        for _ in range(20):
            observe(dict(gf=gate/2, gh=gate/4))
        return eps

    with patch.object(sensors, "encode", check_input), patch.object(rpc, "physical", stub):
        result = worker.plan(9100, 52, packet)
    np.testing.assert_array_equal(result["noise"], rpc.keyed_noise("recog07", 9100, 52, 0).numpy())
    assert result["target"].shape == (16, 8) and result["gates"].shape == (20, 16, 3)
    assert np.all(result["gates"][:, :, 1] == -1)


if __name__ == "__main__":
    lease_case(Path(sys.argv[1]))
    worker_case()
