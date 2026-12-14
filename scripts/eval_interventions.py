"""Counterfactual interventions on the tactile history and the video history.

Every arm sees the same windows, the same latent noise and the same flow noise;
only one input stream is perturbed, so the reported change is attributable to that
stream. Video interventions are applied to the frames BEFORE the V-JEPA encode.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_policy import held_out_windows, window_seed
from scripts.train_policy import (DIM, RAW_DIM, FrozenTactileTokenizer, encode_conditioning,
                                  load_policy, load_video_head)
from tacloop.data import DEFAULT_CACHE, EpisodeDataset
from tacloop.splits import split_names
from tacloop.video_memory import VideoMemory

TACTILE_MODES = ("real", "shift", "repeat_last", "donor", "early")
VIDEO_MODES = ("real", "repeat_last", "reverse_early", "shuffle")


def tact(t, mode, seed=0):
    """t: (B, 2, T, H, W). Returns an intervened copy."""
    if mode == "real":
        return t
    if mode == "shift":                       # older history: drop the newest 4 frames
        return torch.cat([t[:, :, :4], t[:, :, :-4]], dim=2)
    if mode == "repeat_last":                 # no temporal information after frame 0
        return t[:, :, -1:].expand(-1, -1, t.shape[2], -1, -1).clone()
    if mode == "early":                       # the approach phase only
        return t[:, :, :4].mean(dim=2, keepdim=True).expand(-1, -1, t.shape[2], -1, -1).clone()
    raise ValueError(mode)


def cams(c, mode, seed=0):
    """c: (B, 2, T, 3, H, W). Returns an intervened copy, before the encoder."""
    if mode == "real":
        return c
    if mode == "repeat_last":
        return c[:, :, -1:].expand(-1, -1, c.shape[2], -1, -1, -1).clone()
    if mode == "reverse_early":               # keep the last 8 frames, reverse the rest
        early, recent = c[:, :, :-8].flip(2), c[:, :, -8:]
        return torch.cat([early, recent], dim=2)
    if mode == "shuffle":
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(c.shape[2], generator=g)
        return c[:, :, perm].clone()
    raise ValueError(mode)


@torch.inference_mode()
def run_window(policy, tokenizer, video, dataset, index, window, seed, tac_mode, cam_mode, device):
    sample = dataset.sample(index, load_cams=True)
    tactile = tact(sample["tactile"][None].to(device), tac_mode)
    frames = cams(sample["cams"][None].to(device), cam_mode, seed=window_seed(seed, window, "shuffle"))
    tokens = tokenizer.encode_tactile(tactile)
    memory = video.project(video.encode_pooled(frames))
    proprio = sample["proprio"][None].to(device)
    g = torch.Generator().manual_seed(window_seed(seed, window, "sample"))
    latent = torch.randn((1, policy.horizon, policy.action_dim), generator=g,
                         dtype=proprio.dtype).to(device)
    action, reads = policy.sample(tokens, memory, proprio, shape=latent, return_diagnostics=True)
    return action[0], reads


def tv(before, after):
    """Mean total-variation distance between video attention maps, per loop."""
    b, a = before[0], after[0]
    return [float((x["video"].float() - y["video"].float()).abs().sum(-1).mean())
            for x, y in zip(b, a)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--read-mode", choices=("refresh", "fixed", "reuse"))
    ap.add_argument("--tactile-modes", default=",".join(TACTILE_MODES[1:]))
    ap.add_argument("--video-modes", default=",".join(VIDEO_MODES[1:]))
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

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
    index_of = {(e, t): i for i, (e, t) in enumerate(dataset.samples)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = FrozenTactileTokenizer(ckpt["tokenizer"]).to(device)
    video = VideoMemory(dim=DIM, raw_dim=RAW_DIM).eval()
    load_video_head(video, ckpt)
    video.to(device)
    policy.to(device)

    tac_modes = [m for m in args.tactile_modes.split(",") if m]
    cam_modes = [m for m in args.video_modes.split(",") if m]
    rows = []
    with torch.inference_mode():
        for window in sorted(groups):
            index = index_of[window]
            base, base_reads = run_window(policy, tokenizer, video, dataset, index, window,
                                          args.seed, "real", "real", device)
            target = dataset.sample(index, load_cams=False)["action"].to(device).double()
            rows.append({"window": window, "mode": "real",
                         "mse": float((base.double() - target).pow(2).mean()),
                         "action_shift": 0.0, "read_tv": [0.0] * len(base_reads[0])})
            for tag, modes in (("tactile", [(m, "real") for m in tac_modes]),
                               ("video", [("real", m) for m in cam_modes])):
                for tm, cm in modes:
                    act, reads = run_window(policy, tokenizer, video, dataset, index, window,
                                            args.seed, tm, cm, device)
                    rows.append({"window": window, "mode": f"{tag}:{tm if tag=='tactile' else cm}",
                                 "mse": float((act.double() - target).pow(2).mean()),
                                 "action_shift": float((act - base).norm() / base.norm().clamp_min(1e-8)),
                                 "read_tv": tv(base_reads, reads)})
    summary = {}
    for row in rows:
        summary.setdefault(row["mode"], []).append(row)
    report = {"ckpt": str(args.ckpt), "windows": len(groups),
              "read_mode": policy.model.read_mode, "fusion": policy.model.casr.fusion,
              "modes": {m: {"mse": float(np.mean([r["mse"] for r in rs])),
                            "action_shift": float(np.mean([r["action_shift"] for r in rs])),
                            "read_tv": [float(x) for x in np.mean([r["read_tv"] for r in rs], axis=0)]}
                        for m, rs in summary.items()}}
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    dataset.close()


if __name__ == "__main__":
    main()
