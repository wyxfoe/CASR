"""The overfit experiment may cache immutable encoder outputs, never the projection."""

from types import SimpleNamespace

import torch

from scripts.train_policy import encode_conditioning


def test_frozen_batch_cache_keeps_projection_live_and_ordered():
    reads = []

    def frame(ep, t):
        reads.append((ep, t))
        return torch.tensor([int(ep[-1]), t], dtype=torch.float32)

    data = SimpleNamespace(camera_window=frame)
    batch = {"episode": ["ep1", "ep2"], "t": torch.tensor([31, 47]), "tactile": torch.ones(2, 1)}
    project = torch.nn.Linear(2, 2)
    video = SimpleNamespace(encode_pooled=lambda x: x + 1.0, project=project)
    tokenizer = SimpleNamespace(encode_tactile=lambda x: x * 2.0)
    frozen = {}

    def run(**kw):
        return encode_conditioning(tokenizer, video, data, batch, torch.device("cpu"), **kw)

    online = run()
    options = dict(frozen_batches=frozen, frozen_limit=1)
    miss = run(**options)
    hit = run(**options)
    for a, b, c in zip(online, miss, hit):
        assert torch.equal(a, b) and torch.equal(a, c)
    assert len(reads) == 4 and len(frozen) == 1
    assert all(not x.requires_grad for pair in frozen.values() for x in pair)
    grad_a, = torch.autograd.grad(online[1].sum(), project.weight)
    grad_b, = torch.autograd.grad(hit[1].sum(), project.weight)
    assert torch.equal(grad_a, grad_b) and grad_a.norm() > 0
    with torch.no_grad():
        project.bias.add_(1.0)
    updated = run(**options)[1]
    torch.testing.assert_close(updated, hit[1] + 1)
    assert len(reads) == 4
    batch["episode"].reverse()
    batch["t"] = batch["t"].flip(0)
    torch.testing.assert_close(run(**options)[1], updated.flip(0))
    assert len(reads) == 6 and len(frozen) == 1
    batch["t"] += 8
    run(**options)
    assert len(reads) == 8 and len(frozen) == 1
