"""Checked GPU-resident uint8 bank and native two-step DiffusionPolicy batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vt_baselines.common import digest, read, sha

from .model import INPUTS, observation
from .prepare import RECIPE, shard, stats
from .protocol import EDGE, H, NTRAIN, NVAL, PROBE, SENSORS, TICKS, check, indices
from .worker import online

ROWS_SHA = "359e17cd8c84eda8923c84d2787cb4a908d7134c0188c8da77ea65a44a191d4c"


def load_bank(cache, device):
    plan, stamp = read(cache / "plan.json"), read(cache / "complete.json")
    rows = plan["rows"]
    check(plan["recipe"] == RECIPE and stamp["plan_sha256"] == sha(cache / "plan.json")
          and digest(rows) == ROWS_SHA and stamp["probe_sha256"] == sha(cache / "probe.npz")
          and plan["source"] == {f: sha(Path(__file__).with_name(f)) for f in ("prepare.py", "protocol.py")},
          "wrong Recog input bank")
    with np.load(cache / "probe.npz", allow_pickle=False) as z:
        probe = dict(z)
    n = NTRAIN + NVAL
    images = torch.empty((n, 4, EDGE, EDGE, 3), dtype=torch.uint8, device=device)
    xs, ys, states, targets, prev, ids = [], [], [], [], [], []
    pos = 0
    for r in rows:
        path = shard(cache, r)
        check(sha(path) == stamp["episodes"][str(r["seed"])], "sensor checksum " + r["name"])
        with np.load(path, allow_pickle=False) as z:
            x, y, views = z["state"], z["actions"], z["images"]
        t, previous, index = indices(r["frames"])
        check(x.shape == (r["frames"], 9) and y.shape == (r["frames"], 8)
              and x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
              and views.shape == (len(t), 4, EDGE, EDGE, 3) and views.dtype == np.uint8, r["name"])
        images[pos:pos+len(t)].copy_(torch.from_numpy(views))
        states.append(x[t])
        targets.append(y[index])
        prev.append(pos + previous)
        ids.append(np.column_stack((np.full_like(t, r["seed"]), t)))
        if r["split"] == "train":
            xs.append(x)
            ys.append(y)
        pos += len(t)
    moments = stats(np.concatenate(xs), np.concatenate(ys))
    check(moments == stamp["stats"] and digest(moments) == stamp["stats_sha256"]
          and pos == n, "training-only statistics mismatch")
    return dict(images=images, ids=np.concatenate(ids), probe=probe, stats=moments,
                cache_sha256=sha(cache / "complete.json"), plan_sha256=stamp["plan_sha256"],
                state=torch.as_tensor(np.concatenate(states), device=device),
                target=torch.as_tensor(np.concatenate(targets), device=device),
                prev=torch.as_tensor(np.concatenate(prev), device=device))


def batch(bank, idx):
    prev = bank["prev"][idx]
    ix = torch.stack((prev, idx), dim=1)
    obs = observation(bank["state"][ix], bank["images"][ix])
    mask = torch.zeros((len(idx), H), device=idx.device, dtype=torch.bool)
    mask[:, 0] = prev == idx
    y = torch.cat((bank["target"][prev, :1], bank["target"][idx, :-1]), dim=1)
    return {**obs, "action": y, "action_is_pad": mask}


def packet(probe, t):
    check(t in TICKS, "only the two registered validation requests")
    ix = [max(0, t-1), t]
    return probe["state"][ix], {k: probe[k][ix] for k in SENSORS}


def check_adapter(bank, device):
    ids = bank["ids"]
    start = np.flatnonzero(ids[:, 1] == 0)
    check(len(start) == 90 and start[80] == NTRAIN and tuple(ids[NTRAIN]) == (PROBE, 0), "episode boundaries")
    expected = np.arange(len(ids)) - (ids[:, 1] > 0)
    np.testing.assert_array_equal(bank["prev"].cpu().numpy(), expected)
    np.testing.assert_array_equal(ids[expected, 0], ids[:, 0])
    np.testing.assert_array_equal(ids[expected, 1], np.maximum(0, ids[:, 1]-1))
    # All episode boundaries and first replans. Keep the large image gathers bounded.
    for at in torch.as_tensor((start[:, None] + [0, 1, 4]).ravel(), device=device).split(16):
        data = batch(bank, at)
        before = bank["prev"][at]
        check(torch.equal(data["action"][:, 0], bank["target"][before, 0])
              and torch.equal(data["action"][:, 1:], bank["target"][at, :-1])
              and torch.equal(data["action_is_pad"][:, 0], at == before)
              and not data["action_is_pad"][:, 1:].any(), "causal window or mask")
    for t in TICKS:
        offline = batch(bank, torch.tensor([NTRAIN+t], device=device))
        worker = online(*packet(bank["probe"], t), device)
        check(all(torch.equal(offline[k], worker[k]) for k in INPUTS), "worker pixel or state mismatch")
