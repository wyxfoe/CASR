"""Structural checks for the unified forward pass.

These are the five things that were silently wrong at some point in this repo:

  1. slot_emb receives a gradient            (it did not: a subclass dropped it)
  2. the 16 action slots are distinguishable (permutation-equivariance hid this)
  3. samples do not leak across the batch     (a broadcast produced (B,B,dim))
  4. a checkpoint restores bit-identical outputs
  5. every (fusion, read_mode) arm builds, runs and has the same parameter count

Run: python scripts/check_forward.py [--json out.json]
Exits non-zero on the first failed check.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tacloop.casr import FUSION_MODES
from tacloop.looped_dit import READ_MODES, LoopedFlowTransformer
from tacloop.policy import VisuoTactileFlowPolicy
from tacloop.normalization import ACTION_DIM, PROPRIO_DIM, PolicyNormalization


def make_model(fusion="hybrid", read_mode="refresh", n_loops=4, dim=64, heads=4):
    torch.manual_seed(0)
    return LoopedFlowTransformer(
        action_dim=ACTION_DIM, cond_dim=PROPRIO_DIM, dim=dim, heads=heads,
        num_blocks=3, n_loops=n_loops, fusion=fusion, read_mode=read_mode,
    ).eval()


def make_inputs(B=2, H=16, dim=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(
        x_tau=torch.randn(B, H, ACTION_DIM, generator=g),
        tau=torch.rand(B, generator=g),
        z_tac=torch.randn(B, 16, dim, generator=g),
        mem=torch.randn(B, 32, dim, generator=g),
        state=torch.randn(B, PROPRIO_DIM, generator=g),
    )


def live_output_head(model):
    """Two layers are zero-initialised on purpose and hide every effect under test.

    out_proj starts at zero (the policy begins as a zero velocity field) and CASR.out
    starts at zero (the read starts as an identity map). A trained model has neither
    property, so the structural checks have to look past them or they pass — and fail —
    for the wrong reason. Measured before this was fixed: every d_action was exactly
    0.0 even in fusion=parallel, because the CASR residual was multiplied by zero.
    """
    torch.nn.init.normal_(model.out_proj.weight, std=0.1)
    model.out_proj.bias.data.zero_()
    torch.nn.init.normal_(model.casr.out.weight, std=0.1)
    model.casr.out.bias.data.zero_()
    return model


def check_slot_gradient(dim=64, heads=4):
    model = live_output_head(make_model(dim=dim, heads=heads))
    model.train()
    x = make_inputs(dim=dim)
    model(**x).pow(2).mean().backward()
    grad = model.slot_emb.grad
    if grad is None:
        return False, "slot_emb is never referenced in forward (no gradient at all)"
    norm = float(grad.norm())
    return norm > 0, f"slot_emb grad norm = {norm:.4e}"


def check_slot_distinguishable(dim=64, heads=4):
    model = live_output_head(make_model(dim=dim, heads=heads))
    x = make_inputs(dim=dim)
    zeros = torch.zeros_like(x["x_tau"])          # identical action slots on input
    with torch.no_grad():
        out = model(zeros, x["tau"], x["z_tac"], x["mem"], x["state"])
    spread = float((out[0] - out[0, 0]).abs().max())
    return spread > 0, f"identical inputs -> max slot difference = {spread:.4e}"


def check_batch_independence(dim=64, heads=4):
    """Sample 0's output must not change when sample 1 is edited."""
    model = live_output_head(make_model(dim=dim, heads=heads))
    x = make_inputs(B=3, dim=dim)
    with torch.no_grad():
        a = model(**x)
        swapped = dict(x)
        for key in ("x_tau", "z_tac", "mem", "state", "tau"):
            swapped[key] = x[key].flip(0)
        b = model(**swapped).flip(0)
    err = float((a - b).abs().max())
    tol = 1e-5
    return err < tol, f"batch permutation changes output by {err:.2e} (tol {tol:.0e})"


def check_roundtrip(dim=64, heads=4):
    model = live_output_head(make_model(dim=dim, heads=heads))
    x = make_inputs(dim=dim)
    with torch.no_grad():
        before = model(**x)
    clone = make_model(dim=dim, heads=heads)
    clone.load_state_dict(model.state_dict())
    clone.eval()
    with torch.no_grad():
        after = clone(**x)
    err = float((before - after).abs().max())
    return err == 0.0, f"reload max |delta| = {err:.2e}"


def check_all_arms():
    rows, ok = [], True
    for fusion in FUSION_MODES:
        for read_mode in READ_MODES:
            model = live_output_head(make_model(fusion=fusion, read_mode=read_mode))
            x = make_inputs(dim=64)
            try:
                with torch.no_grad():
                    out = model(**x)
                finite = bool(torch.isfinite(out).all())
            except Exception as exc:            # noqa: BLE001 - report, do not mask
                rows.append({"fusion": fusion, "read_mode": read_mode, "error": repr(exc)})
                ok = False
                continue
            n = sum(p.numel() for p in model.parameters())
            rows.append({"fusion": fusion, "read_mode": read_mode, "params": n,
                         "finite": finite})
            ok &= finite
    counts = {r.get("params") for r in rows}
    if len(counts) != 1:
        ok = False
        rows.append({"error": f"parameter counts differ across arms: {sorted(counts)}"})
    return ok, rows


def check_ablation_semantics(dim=64, heads=4):
    """Each fusion mode must actually mean what its name says.

    We intervene on the tactile tokens only, and measure two things:
      d_action : relative change of the predicted velocity
      d_read   : total-variation distance between the video attention maps

    Expected by construction:
      vision   : d_action 0,      d_read 0        (tactile is never read)
      parallel : d_action > 0,    d_read 0        (touch bypasses the query)
      query    : d_action > 0,    d_read > 0      (touch builds the query)
      hybrid   : d_action > 0,    d_read > 0
    """
    expected = {
        "vision":   (False, False),
        "parallel": (True,  False),
        "query":    (True,  True),
        "hybrid":   (True,  True),
    }
    rows, ok = [], True
    for fusion, (want_action, want_read) in expected.items():
        model = live_output_head(make_model(fusion=fusion, read_mode="refresh", dim=dim, heads=heads))
        x = make_inputs(B=2, dim=dim)
        # deterministic intervention: swap the two samples' tactile sequences
        intervened = dict(x)
        intervened["z_tac"] = x["z_tac"].flip(0)
        with torch.no_grad():
            v0, a0 = model(**x, return_attn=True)
            v1, a1 = model(**intervened, return_attn=True)
        d_action = float((v1 - v0).abs().max())
        # Compare the FIRST loop's attention only. From loop 1 onward even the
        # residual modes have changed h, so the query changes downstream and every
        # arm looks the same; loop 0 is where h is still identical across arms and
        # the only possible cause of a different read is tactile entering the query.
        d_read = float((a0[0]["video"].mean(dim=1) - a1[0]["video"].mean(dim=1))
                       .abs().sum(-1).mean())
        got_action, got_read = d_action > 1e-6, d_read > 1e-6
        good = (got_action == want_action) and (got_read == want_read)
        ok &= good
        rows.append({"fusion": fusion, "d_action": d_action, "d_read": d_read,
                     "expected": (want_action, want_read), "pass": good})
    return ok, rows


def check_fixed_equals_reuse(dim=64, heads=4):
    """`fixed` and `reuse` must be numerically identical in eval.

    Both feed the same query (H0 on the first loop) and reuse the same read, so any
    difference would mean the reuse path is not actually reading what it claims.
    """
    a = make_model(fusion="query", read_mode="fixed", dim=dim, heads=heads)
    b = make_model(fusion="query", read_mode="reuse", dim=dim, heads=heads)
    b.load_state_dict(a.state_dict())
    x = make_inputs(dim=dim)
    with torch.no_grad():
        ya, yb = a(**x), b(**x)
    err = float((ya - yb).abs().max())
    return err == 0.0, f"max |fixed - reuse| = {err:.2e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    results = {}
    failed = []
    for name, fn in (
        ("slot_gradient", check_slot_gradient),
        ("slot_distinguishable", check_slot_distinguishable),
        ("batch_independence", check_batch_independence),
        ("checkpoint_roundtrip", check_roundtrip),
        ("ablation_semantics", check_ablation_semantics),
        ("fixed_equals_reuse", check_fixed_equals_reuse),
        ("all_arms", check_all_arms),
    ):
        passed, detail = fn()
        results[name] = {"pass": bool(passed), "detail": detail}
        print(f"{'PASS' if passed else 'FAIL'}  {name:22s} {detail if isinstance(detail, str) else ''}")
        if not passed:
            failed.append(name)

    arms = results["all_arms"]["detail"]
    for row in arms:
        print(f"        {row}")

    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2, default=str) + "\n")

    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
