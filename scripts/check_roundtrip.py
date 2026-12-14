"""Check policy, normalization and video-head checkpoint round-trip."""

import argparse
import io
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_policy import POLICY_KWARGS, build_policy, load_policy
from tacloop.video_memory import VideoMemory
from tacloop.normalization import RAW_PROPRIO_DIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="runs/roundtrip.pt")
    ap.add_argument("--no-jepa", action="store_true", help="skip loading V-JEPA weights")
    args = ap.parse_args()

    torch.manual_seed(0)
    norm = {f"{group}_{moment}": 0.5 + torch.rand(width)
            for group, width in (("proprio", POLICY_KWARGS["cond_dim"]), ("action", POLICY_KWARGS["action_dim"]))
            for moment in ("mean", "std")}
    p1, m1 = build_policy(norm, POLICY_KWARGS).eval(), VideoMemory(dim=512).eval()

    # deterministic probe input
    torch.manual_seed(1)
    x_tau = torch.randn(2, 16, 8)
    tau = torch.tensor([0.3, 0.7])
    z_tac = torch.randn(2, 16, 512)
    state = torch.randn(2, RAW_PROPRIO_DIM)
    raw_memory = torch.randn(2, m1.n_tok, m1.raw_dim)

    with torch.no_grad():
        p1.model.out_proj.weight.normal_(std=0.02)
        mem1 = m1.project(raw_memory)
        out1 = p1.model(x_tau, tau, z_tac, mem1, p1.norm.proprio(state))
        sample1 = p1.sample(z_tac, mem1, state, shape=x_tau)

    buf = io.BytesIO()
    torch.save({
        "policy": p1.state_dict(),
        "policy_kwargs": POLICY_KWARGS,
        "norm": norm,
        "video_head": {k: v for k, v in m1.state_dict().items() if not k.startswith("jepa.")},
    }, buf)
    buf.seek(0)
    ckpt = torch.load(buf, map_location="cpu", weights_only=True)

    torch.manual_seed(999)                       # different init on purpose
    p2, m2 = load_policy(ckpt).eval(), VideoMemory(dim=512).eval()
    missing_m = m2.load_state_dict(ckpt["video_head"], strict=False)

    with torch.no_grad():
        mem2 = m2.project(raw_memory)
        out2 = p2.model(x_tau, tau, z_tac, mem2, p2.norm.proprio(state))
        sample2 = p2.sample(z_tac, mem2, state, shape=x_tau)

    d = (out1 - out2).abs().max().item()
    head_missing = [k for k in missing_m.missing_keys if not k.startswith("jepa.")]
    print(f"video_head missing(non-jepa)={head_missing} unexpected={list(missing_m.unexpected_keys)}")
    assert not (head_missing or missing_m.unexpected_keys), "video head not fully restored"
    torch.testing.assert_close(mem1, mem2)
    torch.testing.assert_close(sample1, sample2)
    print(f"max |out1-out2| = {d:.3e}")
    assert d < 1e-5, "round-trip mismatch: video head or policy not fully restored"
    n_head = sum(v.numel() for k, v in m1.state_dict().items() if not k.startswith("jepa."))
    print(f"OK  restored video head tensors ({n_head} scalars), policy and normalization")


if __name__ == "__main__":
    main()
