"""Join the immutable training cache and the actual L20 worker before issuing a key."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from recog07_freeze_common import MODES, WINDOWS, TASK, normalize, frames, history, require
from recog07_freeze_dispatch import atomic, now, read, sha, verify_fixed
from recog07_freeze_train_cache import load_sample, load_stats, manifests
from recog07_freeze_train_data import PROBE, TICKS, array_sha
from recog07_freeze_worker import error
from openvitac_readout import build_readout
from train_tacmind import noise, readout


def trace_model(parts, mode, q, video, touch, eps):
    """Observe the real block1 hook before the zero-initialized output projection.

    Re-evaluate only the two attention products from captured projections. This
    identifies exactly which sum entered each LayerNorm without editing a weight.
    """
    casr = parts["casr"]
    require(casr.fusion == mode and len(parts["net"].transformer_blocks) == 4,
            "unexpected policy")
    seen = {}

    def watch(label, module, stack):
        def capture(_, inputs, result):
            require(label not in seen, "ambiguous repeated read")
            seen[label] = inputs, result

        stack.callback(module.register_forward_hook(capture).remove)

    with ExitStack() as stack, torch.no_grad():
        watch("block1", parts["net"].transformer_blocks[0], stack)
        watch("casr", casr, stack)
        for name in ("q_act", "k_tac", "v_tac", "q_vid", "k_vid", "v_vid",
                     "norm_h", "norm_q", "norm_out"):
            watch(name, getattr(casr, name), stack)
        velocity = readout(parts, touch.float(), video)
        result = velocity(eps, torch.zeros(len(eps), device=q.device), global_cond=q)
        require(result.shape == (len(q), 16, 8) and torch.isfinite(result).all(),
                "invalid velocity")
        h, z, m = seen["casr"][0]
        require(torch.equal(h, seen["block1"][1]) and torch.equal(z, touch.float())
                and m.shape == (len(q), 64, 512) and m.isfinite().all()
                and z.shape == (len(q), 16, 512), "incorrect block, touch or projected memory")
        hn = seen["norm_h"][1]
        ch = casr._mha(*(seen[n][1] for n in ("q_act", "k_tac", "v_tac")))
        cv = casr._mha(*(seen[n][1] for n in ("q_vid", "k_vid", "v_vid")))
        expected_q = hn + ch if mode == "query" else hn
        expected_sum = cv + casr.tac_gate * ch if mode == "parallel" else cv
        actual_q = seen["norm_q"][0][0]
        actual_sum = seen["norm_out"][0][0]
        require(torch.isfinite(ch).all() and ch.abs().max() > 0 and casr.tac_gate.item() == 1
                and torch.equal(actual_q, expected_q) and torch.equal(actual_sum, expected_sum)
                and torch.equal(seen["q_vid"][0][0], seen["norm_q"][1])
                and bool((actual_q != hn).any()) == (mode == "query")
                and bool((actual_sum != cv).any()) == (mode == "parallel"),
                "wrong tactile path through CASR")
        require(int(torch.count_nonzero(casr.out.weight)) == 0 and
                int(torch.count_nonzero(casr.out.bias)) == 0, "changed initialization")
        windows = []
        for i, window in enumerate(WINDOWS):
            ix = i * len(TICKS) + len(TICKS) - 1
            windows.append(dict(window=window, contact_t=TICKS[-1],
                                tactile_context_rms=float(ch[ix].square().mean().sqrt()),
                                query_change_rms=float((actual_q[ix]-hn[ix]).square().mean().sqrt()),
                                direct_residual_rms=float((actual_sum[ix]-cv[ix]).square().mean().sqrt())))
        require(all(x["tactile_context_rms"] > 0 and
                    (x["query_change_rms"] > 0) == (mode == "query") and
                    (x["direct_residual_rms"] > 0) == (mode == "parallel") for x in windows),
                "contact path inactive")
    with torch.enable_grad():
        require(parts["memory"].project(video[:1].float()).requires_grad, "projection frozen")
    return dict(mode=mode, window_checks=windows, tokens=list(m.shape),
                block1_exact=True, output_projection_untouched=True)


def join(run, worker, audit):
    spec = read(run / "control/protocol.json")["checks"]
    a = read(audit)
    b = read(worker / "completed.json")
    cache = run / "train/features"
    require(a["windows"] == [20933, 2318] and a["test_payloads"] == 0
            and b["passed"] is True and b["resets"] == 0 and b["episode"] == spec["episode"] == PROBE
            and b["ticks"] == spec["ticks"] == list(TICKS), "incomplete inputs")
    for p, h in b["source_sha256"].items():
        require(sha(Path(__file__).parent / p) == h, f"changed worker source {p}")
    batches, comparisons = [], []
    for w in WINDOWS:
        plan, common, _ = manifests(cache, w)
        require(all(plan[k] == v for k, v in b["sensor"].items()) and
                plan["ae"] == a["ae"] and plan["no_vq"] is True and plan["split_sha256"] == a["split"],
                "calibration, split or encoder mismatch")
        name = w+".npz"
        require(sha(worker/name) == b["sha256"][name], "unverified worker feature bytes")
        with np.load(worker/name, allow_pickle=False) as raw:
            tensors = {k: raw[k] for k in raw.files}
        for i, t in enumerate(TICKS):
            item = load_sample(cache, w, PROBE, t)
            row = b["windows"][w][i]
            source, = [r for r in a["packets"] if (r["window"], r["t"]) == (w, t)]
            require(row["exact"] and row["t"] == t and int(tensors["ticks"][i]) == t
                    and row["rgb_indices"] == list(frames(t, w)) and row["touch_indices"] == list(history(t))
                    and row["input_sha256"]["rgb"] == common["probe_rgb"][w][str(t)]
                    and all(row["input_sha256"][k] == source[k] for k in ("rgb", "state", "touch"))
                    and np.array_equal(tensors["q"][i], item["q"]), "different inputs")
            detail = dict(window=w, t=t, q_exact=True, input_sha256=row["input_sha256"])
            for key, raw_key in (("visual", "video"), ("touch", "touch")):
                detail[key] = error(tensors[raw_key][i], item[raw_key])
                require(detail[key]["rel_l2"] <= spec["cross_batch_rel_l2"][key],
                        f"mixed precision limit {w} {t} {key}: {detail[key]}")
            latent = row["tactile_stats"]
            require(len(latent) == 2 and all(np.isfinite(x["variance"]) and x["variance"] > 0 and
                    x["nonzero"] > 0 for x in latent), "empty real tactile features")
            detail["finger_variances"] = [x["variance"] for x in latent]
            comparisons.append(detail)
            batches.append(item)
    return batches, comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "worker", "audit", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    args = p.parse_args()
    run = args.run.resolve()
    require(torch.cuda.device_count() == 1 and not args.out.exists(), "exclusive preflight")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    report = dict(started=now(), git=os.environ["CASR_GIT_REVISION"], fixed=verify_fixed(run/"control"),
                  gpu=os.environ["CASR_GPU_UUID"], updates=0, resets=0, episode=PROBE,
                  worker_sha256=sha(args.worker/"completed.json"), audit_sha256=sha(args.audit),
                  cache_sha256=sha(run/"train/features/complete.json"), paths=[])
    samples, report["samples"] = join(run, args.worker, args.audit)
    q, video, touch = [torch.as_tensor(np.stack([s[k] for s in samples]), device=device)
                       for k in ("q", "video", "touch")]
    stats = {k:torch.as_tensor(v, device=device) for k, v in load_stats(run/"train/features").items()}
    c = normalize(q, stats)
    require(torch.equal(c[:3], c[3:]) and torch.isfinite(c).all()
            and torch.equal(touch[:3], touch[3:]), "S3 or shared touch mismatch")
    report["normalized_state_sha256"] = [array_sha(v) for v in c[:3].cpu().numpy()]
    eps = torch.stack([noise(0, TASK, PROBE, t) for _ in WINDOWS for t in TICKS]).to(device)
    for mode in MODES:
        torch.manual_seed(0)
        model = build_readout(mode, 9, device).eval()
        h = hashlib.sha256()
        for name, tensor in sorted(model.state_dict().items()):
            h.update(name.encode())
            h.update(tensor.cpu().contiguous().numpy().tobytes())
        path = trace_model(model, mode, c, video, touch, eps)
        report["paths"].append(dict(**path, init_sha256=h.hexdigest()))
        del model
    require(len({r["init_sha256"] for r in report["paths"]}) == 1, "inconsistent common initial weights")
    report.update(passed=True, finished=now())
    atomic(args.out, report)
    print("JOINED", sha(args.out), flush=True)


if __name__ == "__main__":
    main()
