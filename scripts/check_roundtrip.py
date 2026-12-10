"""Checkpoint round-trip: save -> construct fresh models -> load -> compare outputs.

Covers the part that was missing: the video head (proj + camera/time/space
embeddings) must come back exactly, otherwise a resumed run silently differs.
"""

import argparse
import io

import torch

from tacloop.policy import VisuoTactileFlowPolicy
from tacloop.video_memory import VideoMemory, indices

POLICY_KWARGS = {"action_dim": 8, "cond_dim": 15, "horizon": 16, "dim": 512}


def build():
    return VisuoTactileFlowPolicy(**POLICY_KWARGS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="runs/roundtrip.pt")
    ap.add_argument("--no-jepa", action="store_true", help="skip loading V-JEPA weights")
    args = ap.parse_args()

    torch.manual_seed(0)
    p1, m1 = build(), VideoMemory(dim=512)
    p1.eval(); m1.eval()

    # deterministic probe input
    torch.manual_seed(1)
    x_tau = torch.randn(2, 16, 8)
    tau = torch.tensor([0.3, 0.7])
    z_tac = torch.randn(2, 16, 512)
    state = torch.randn(2, 15)

    with torch.no_grad():
        mem1 = m1.project(torch.randn(2, m1.n_tok, m1.raw_dim))
        out1 = p1.model(x_tau, tau, z_tac, mem1, state)

    buf = io.BytesIO()
    torch.save({
        "policy": p1.state_dict(),
        "video_head": {k: v for k, v in m1.state_dict().items() if not k.startswith("jepa.")},
    }, buf)
    buf.seek(0)
    ckpt = torch.load(buf, map_location="cpu", weights_only=False)

    torch.manual_seed(999)                       # different init on purpose
    p2, m2 = build(), VideoMemory(dim=512)
    missing_p = p2.load_state_dict(ckpt["policy"], strict=True)
    missing_m = m2.load_state_dict(ckpt["video_head"], strict=False)
    p2.eval(); m2.eval()

    with torch.no_grad():
        torch.manual_seed(1)
        mem2 = m2.project(torch.randn(2, m2.n_tok, m2.raw_dim))
        out2 = p2.model(x_tau, tau, z_tac, mem2, state)

    d = (out1 - out2).abs().max().item()
    print(f"policy missing={list(missing_p.missing_keys)} unexpected={list(missing_p.unexpected_keys)}")
    head_missing = [k for k in missing_m.missing_keys if not k.startswith("jepa.")]
    print(f"video_head missing(non-jepa)={head_missing} unexpected={list(missing_m.unexpected_keys)}")
    assert not head_missing, "video head not fully restored"
    print(f"max |out1-out2| = {d:.3e}")
    assert d < 1e-5, "round-trip mismatch: video head or policy not fully restored"
    n_head = sum(v.numel() for k, v in m1.state_dict().items() if not k.startswith("jepa."))
    print(f"OK  restored video head tensors ({n_head} scalars) + policy")


if __name__ == "__main__":
    main()
