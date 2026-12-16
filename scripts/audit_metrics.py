"""Per-dimension decomposition of the evaluation quantities.

For every action channel and horizon: SSE, MAE, RMSE, hold-baseline error, a
channel-mean predictor, and the ground-truth motion energy. Joints (0..6) and the
gripper (7) are grouped separately, in raw action units. Nothing here changes a
shipped metric.
"""
import argparse, json, sys
from contextlib import ExitStack
from pathlib import Path
import numpy as np, torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import save_arrays, save_json, window_metadata
from scripts.eval_policy import evaluate_windows, held_out_windows, prediction_hash
from scripts.train_policy import (DIM, RAW_DIM, FrozenTactileTokenizer, encode_conditioning,
                                  load_policy, load_video_head)
from tacloop.data import DEFAULT_CACHE, EpisodeDataset
from tacloop.splits import split_names
from tacloop.video_memory import VideoMemory

NAMES = [f"joint{i}" for i in range(7)] + ["gripper"]

def decompose(pred, true, anchor, horizon):
    p, t, a = pred[:, horizon - 1], true[:, horizon - 1], anchor
    err, hold, motion = p - t, a - t, t - a
    mean_err = t.mean(axis=0, keepdims=True) - t   # channel-mean predictor at this horizon
    return {"sse": np.square(err).sum(0), "sae": np.abs(err).sum(0), "n": len(t),
            "hold_sse": np.square(hold).sum(0), "mean_sse": np.square(mean_err).sum(0),
            "motion_energy": np.square(motion).sum(0), "motion_mean": motion.mean(axis=0)}

def grouped(s, lo, hi):
    sse = float(s["sse"][lo:hi].sum()); count = s["n"] * (hi - lo)
    return {"sse": sse, "rmse": float(np.sqrt(sse / count)),
            "mae": float(s["sae"][lo:hi].sum() / count),
            "hold_rmse": float(np.sqrt(s["hold_sse"][lo:hi].sum() / count)),
            "mean_rmse": float(np.sqrt(s["mean_sse"][lo:hi].sum() / count)),
            "motion_rms": float(np.sqrt(s["motion_energy"][lo:hi].sum() / count)),
            "motion_mean": float(s["motion_mean"][lo:hi].mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--read-mode", choices=("refresh", "fixed", "reuse"))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dump", type=Path, help="save per-window pred/target/anchor as npz")
    args = ap.parse_args()
    if any(p and p.exists() for p in (args.json, args.dump)):
        ap.error("Output exists, choose fresh paths")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    policy = load_policy(ckpt)
    if args.read_mode:
        policy.model.read_mode = args.read_mode
    policy.eval()

    dataset = EpisodeDataset(args.cache)
    _, val, test = split_names(ckpt["episodes"])
    names = sorted(val if args.split == "val" else test)
    groups = held_out_windows(dataset, names, args.windows,
                              np.random.default_rng(args.seed), False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = ((torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
           if device.type == "cuda" else None)
    tokenizer = FrozenTactileTokenizer(ckpt["tokenizer"]).to(device)
    video = VideoMemory(dim=DIM, raw_dim=RAW_DIM).eval()
    load_video_head(video, ckpt)
    video.to(device)
    policy.to(device)

    def conditioning(batch):
        return encode_conditioning(tokenizer, video, dataset, batch, device)

    with ExitStack() as stack:
        stack.callback(dataset.close)
        results = evaluate_windows(policy, dataset, groups, args.bs, device, amp,
                                   args.seed, conditioning, intervene=False)

    keys = sorted(results)
    pred, true, anchor = (np.stack([results[key][field].double().numpy() for key in keys])
                          for field in ("prediction", "target", "anchor"))
    save_arrays(args.dump, pred=pred, true=true, anchor=anchor,
                episode=np.array([k[0] for k in keys]), t=np.array([k[1] for k in keys]))

    report = {"ckpt": str(args.ckpt), "split": args.split, **window_metadata(keys, true, anchor),
              "seed": args.seed, "prediction_sha256": prediction_hash(results),
              "read_mode": policy.model.read_mode, "fusion": policy.model.casr.fusion,
              "channels": NAMES, "horizons": {}}
    for horizon in (1, 8, 16):
        s = decompose(pred, true, anchor, horizon)
        per_dim = {NAMES[i]: {"sse": float(s["sse"][i]),
                              "rmse": float(np.sqrt(s["sse"][i] / s["n"])),
                              "mae": float(s["sae"][i] / s["n"]),
                              "hold_rmse": float(np.sqrt(s["hold_sse"][i] / s["n"])),
                              "motion_rms": float(np.sqrt(s["motion_energy"][i] / s["n"])),
                              "motion_mean": float(s["motion_mean"][i])}
                   for i in range(len(NAMES))}
        report["horizons"][horizon] = {"joints": grouped(s, 0, 7),
                                       "gripper": grouped(s, 7, 8),
                                       "per_dim": per_dim}
    save_json(args.json, report)
    if args.json:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
