"""CPU-only contract tests. Synthetic tensors, no model, checkpoint or observation."""
from contextlib import ExitStack

import numpy as np
import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from scripts.paper_nf.E.attention import attention, reconstruct, validate_trace
from scripts.paper_nf.E.evidence import (BRANCHES, INPUTS, OUTPUTS, REVISION, RUN, SELECTION,
                                         fingerprint, seal, validate_ticks, verified, verify)
from scripts.paper_nf.E.probe import Capture
from scripts.paper_nf.E.tables import pairwise_tv, tokens


def projections(n):
    generator = np.random.default_rng(n)
    q, k, v = (generator.standard_normal((20, size, 512), dtype=np.float32) for size in (16, n, n))

    def split(x):
        return torch.from_numpy(x).unflatten(-1, (8, 64)).transpose(1, 2)

    y = scaled_dot_product_attention(split(q), split(k), split(v))
    return q, k, v, y.transpose(1, 2).flatten(2).numpy()


@pytest.mark.parametrize("n", [16, 32, 64])
def test_actual_cpu_sdpa_on_synthetic_projections(n):
    q, k, v, y = projections(n)
    w, check = attention(q, k, v, y)
    assert w.shape == (20, 8, 16, n)
    assert check["max_abs"].max() < 5e-6
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12, rtol=0)
    logits = torch.from_numpy(k[3, :, 128:192]).double() @ torch.from_numpy(q[3, 9, 128:192]).double()
    np.testing.assert_allclose(w[3, 2, 9], (logits / 8).softmax(0).numpy(), atol=1e-14, rtol=0)
    y[19, 15, -1] += .001
    with pytest.raises(ValueError, match="SDPA mismatch"):
        attention(q, k, v, y)


def example(t=52):
    arrays = dict(tau=np.arange(20, dtype=np.float32) / 20,
                  valid=np.full(20, t > 0), x=np.ones((20, 16, 512), np.float32))
    for name, count in BRANCHES.items():
        for key, x in zip(("q", "k", "v", "out"), projections(count)):
            arrays[f"{name}_{key}"] = x
    arrays["gates"] = np.tile(np.array([-1, .25, .75], np.float32), (20, 16, 1))
    arrays["query_input"] = arrays["x"] + .25 * arrays["touch_out"]
    arrays["y"] = arrays["current_out"] + (t > 0) * .75 * arrays["history_out"]
    archived = {k: np.zeros(shape, dtype) for k, (dtype, shape) in OUTPUTS.items()}
    archived["gates"] = arrays["gates"].copy()
    return arrays, dict(t=t, outputs={k: fingerprint(v) for k, v in archived.items()}), archived


def test_zero_history_residual_masks_post_sdpa():
    x, record, archived = example(0)
    validate_trace(x, record, archived)
    with pytest.raises(ValueError, match="no unmasked past"):
        reconstruct(x, record, archived)
    x["y"] += x["history_out"]
    with pytest.raises(ValueError, match="masked history"):
        validate_trace(x, record, archived)


@pytest.mark.parametrize("name", ["valid", "tau", "gates", "query_input", "y", "noise", "target"])
def test_reject_drift_before_analysis(name):
    x, record, archived = example()
    validate_trace(x, record, archived)
    value = (x if name in x else archived)[name]
    if name == "valid":
        value[-1] = False
    else:
        value.flat[-1] += .001
    with pytest.raises(ValueError):
        validate_trace(x, record, archived)


@pytest.mark.parametrize("name", list(INPUTS))
def test_input_dtype_shape_and_byte_integrity(name):
    dtype, shape = INPUTS[name]
    a = np.zeros(shape, dtype=dtype)
    hashes = {name: fingerprint(a)}
    spec = {name: INPUTS[name]}
    verify({name: a}, spec, hashes)
    for bad in (a[None], a.astype(np.float64), np.ones_like(a)):
        with pytest.raises(ValueError, match=name):
            verify({name: bad}, spec, hashes)


def test_only_six_frozen_keys_and_sealed_file(tmp_path):
    validate_ticks(9106, [52, 72, 120, 152])
    validate_ticks(9104, [52, 64])
    for ticks in ([52, 64, 64], [52, 66], [52, 76], [52], [52, 64.0]):
        with pytest.raises(ValueError):
            validate_ticks(9104, ticks)
    file = tmp_path / "trace"
    file.write_bytes(b"test fixture")
    with pytest.raises(ValueError, match="marker"):
        verified(tmp_path, "example")
    seal(tmp_path, dict(kind="example", run=RUN, revision=REVISION, task="recog07", mode="NF",
                        seed=1, scene=9104, steps=552, selection_sha256=SELECTION,
                        requests=[dict(t=52), dict(t=64)]))
    assert verified(tmp_path, "example")["scene"] == 9104
    file.write_bytes(b"different")
    with pytest.raises(ValueError, match="changed trace"):
        verified(tmp_path, "example")


def test_finger_order_temporal_overlap_and_camera_order():
    r = dict(t=52, touch=list(range(21, 53)), history=list(range(21, 52, 2)))
    touch, history, current = [list(tokens(k, r)) for k in ("touch", "history", "current")]
    assert len(touch) == 16 and len(current) == 32 and len(history) == 64
    assert touch[0]["source_indices"] == [21, 22, 23, 24, 25]
    assert touch[1]["source_indices"] == [24, 25, 26, 27, 28, 29]
    assert touch[7]["source_indices"] == [48, 49, 50, 51, 52]
    assert touch[7]["sensor"] == "left" and touch[8]["sensor"] == "right"
    assert history[0]["source_indices"] == list(range(21, 36, 2))
    assert history[16]["source_indices"] == list(range(37, 52, 2))
    assert history[32]["sensor"] == "wristview" and history[32]["slot"] == 0
    assert (history[46]["row"], history[46]["col"]) == (3, 2)
    assert current[-1]["source_indices"] == [52] * 4


def test_tv_is_within_call_and_head():
    p = np.array([[[[1., 0], [0., 1]], [[0., 1], [1., 0]]]])
    assert pairwise_tv(p) == 1
    assert pairwise_tv(p.mean(1)) == 0


def test_disposable_capture_reference_lifetime():
    cap = Capture()
    with torch.inference_mode():
        g = torch.linspace(0, 1, 11)
        cap.rows["tau"] = [v[None] for v in torch.stack((g[:-1], g[:-1] + g.diff() / 2), 1).flatten()]
        cap.rows["start"] = [torch.ones(1, 16, 8)]
        cap.rows["valid"] = [torch.tensor([True])] * 20
        for k, v in (("gq", .25), ("gh", .75)):
            cap.rows[k] = [torch.full((1, 16, 1), v)] * 20
    reply = dict(noise=np.ones((16, 8), np.float32),
                 gates=np.tile(np.array([-1, .25, .75], np.float32), (20, 16, 1)))
    data = cap.arrays(reply, 31)
    assert data["tau"].shape == (20,) and data["gates"].shape == (20, 16, 3)
    cap.rows["tau"].pop()
    with pytest.raises(ValueError, match="number"):
        cap.arrays(reply, 31)


def test_hooks_removed_on_exception():
    read = torch.nn.Module()
    read.mode, read.direct, read.correction, read.shared, read.observer = "NF", False, True, False, None
    read.norm_q = torch.nn.Identity()
    for name in ("attn_cur", "attn_q", "attn_hist"):
        block = torch.nn.Module()
        block.q, block.k, block.v = (torch.nn.Identity() for _ in range(3))
        setattr(read, name, block)
    parts = torch.nn.ModuleDict({"net": torch.nn.Identity(), "casr": read})
    with pytest.raises(RuntimeError), ExitStack() as clean:
        Capture().install(parts, clean)
        assert len(read.attn_hist.k._forward_hooks) == 1
        raise RuntimeError("synthetic interruption")
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in parts.modules())
