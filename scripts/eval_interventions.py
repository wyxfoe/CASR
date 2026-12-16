"""Paired single-modality interventions on the same raw-action windows.

Frame transforms happen before the frozen encoders. Whole-sequence donor swaps
reuse their unmodified encoded inputs. Each comparison shares its Gaussian start.
"""

import argparse
import json
import os
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.action_diagnostics import (EpisodeBootstrap, error_report, save_arrays, save_json,
                                        window_errors, window_metadata)
from scripts.eval_policy import (attention_tv, donor_windows, held_out_windows, prediction_hash,
                                 window_seed)
from scripts.train_policy import DIM, RAW_DIM, FrozenTactileTokenizer, load_policy, load_video_head
from tacloop.data import DEFAULT_CACHE, WINDOW, EpisodeDataset
from tacloop.splits import split_names
from tacloop.video_memory import VideoMemory

TACTILE_MODES = ("shift", "repeat_last", "donor", "early", "rest", "phase_proxy")
VIDEO_MODES = ("repeat_last", "reverse_early", "shuffle", "donor")


def tact(t, mode, seed=0):
    """t: (B, 2, T, H, W). Returns an intervened copy."""
    if mode == "real":
        return t
    if mode == "shift":                       # older history: drop the newest 4 frames
        return torch.cat([t[:, :, :4], t[:, :, :-4]], dim=2)
    if mode == "repeat_last":                 # no temporal information after frame 0
        return t[:, :, -1:].expand(-1, -1, t.shape[2], -1, -1).clone()
    if mode == "early":                       # first four observed frames, no phase label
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


def phase_donors(windows, samples):
    """Different episode, closest normalized decision time. No true phase annotation."""
    last = {}
    for episode, t in samples:
        last[episode] = max(last.get(episode, t), t)
    progress = {(e, t): (t - WINDOW + 1) / max(1, last[e] - WINDOW + 1) for e, t in windows}
    if len({e for e, t in windows}) < 2:
        raise ValueError("phase_proxy needs at least two episodes")
    return {w: min((k for k in windows if k[0] != w[0]),
                   key=lambda k: (abs(progress[k] - progress[w]), k)) for w in windows}


def rest_frames(template, tactile):
    """Tile the training-set rest template, which includes some contact frames."""
    coarse = template.squeeze(3)
    h, w = tactile.shape[-2:]
    if h % coarse.shape[-2] or w % coarse.shape[-1]:
        raise ValueError("Tactile dimensions do not match the rest template")
    frames = coarse.repeat_interleave(h // coarse.shape[-2], dim=-2)
    return frames.repeat_interleave(w // coarse.shape[-1], dim=-1).expand_as(tactile).contiguous()


@torch.inference_mode()
def prepare_windows(dataset, groups, tokenizer, video, seed, tac_modes, cam_modes, device):
    """Read each selected observation once and retain no raw images."""
    rows = {}
    for indices in groups.values():
        for index in indices:
            key = dataset.samples[index]
            sample = dataset.sample(index, load_cams=True)
            tactile = sample["tactile"][None].to(device)
            frames = sample["cams"][None].to(device)
            tokens, memory = {}, {}
            for mode in ("real", *tac_modes):
                if mode not in ("donor", "phase_proxy"):
                    x = rest_frames(tokenizer.rest, tactile) if mode == "rest" else tact(tactile, mode)
                    tokens[mode] = tokenizer.encode_tactile(x).cpu()
            for mode in ("real", *cam_modes):
                if mode != "donor":
                    x = cams(frames, mode, seed=window_seed(seed, key, "shuffle"))
                    memory[mode] = video.project(video.encode_pooled(x)).cpu()
            rows[key] = {"tokens": tokens, "memory": memory, "proprio": sample["proprio"],
                         "target": sample["action"], "anchor": sample["action_now"]}
            if len(rows) % 16 == 0:
                print(f"Encoded {len(rows)} windows", file=sys.stderr, flush=True)
    return rows


def select_inputs(rows, key, tag, donors):
    """Replace only the requested input, keeping the recipient's state and other stream."""
    tokens, memory = rows[key]["tokens"], rows[key]["memory"]
    if tag == "real":
        return tokens["real"], memory["real"]
    stream, mode = tag.split(":")
    if stream == "tactile":
        z = rows[donors[mode][key]]["tokens"]["real"] if mode in donors else tokens[mode]
        return z, memory["real"]
    if stream == "video":
        m = rows[donors[mode][key]]["memory"]["real"] if mode in donors else memory[mode]
        return tokens["real"], m
    raise ValueError(tag)


@torch.inference_mode()
def predict(policy, rows, tags, donors, seed, device, amp):
    predictions = {tag: {} for tag in tags}
    shifts, legacy, full = ({tag: [] for tag in tags} for _ in range(3))
    for i, key in enumerate(sorted(rows), 1):
        proprio = rows[key]["proprio"][None].to(device)
        rng = torch.Generator().manual_seed(window_seed(seed, key, "sample"))
        latent = torch.randn((1, policy.horizon, policy.action_dim), generator=rng,
                             dtype=proprio.dtype).to(device)
        for tag in tags:
            tokens, memory = select_inputs(rows, key, tag, donors)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                action, reads = policy.sample(tokens.to(device), memory.to(device), proprio,
                                              shape=latent, return_diagnostics=True)
            if tag == "real":
                base, original = action, reads
            predictions[tag][key] = {"prediction": action[0].cpu()}
            shifts[tag].append(float((action - base).norm() / base.norm().clamp_min(1e-8)))
            # Preserve the legacy first-call L1 as read_tv. The true TV below
            # uses the original evaluator's half-L1 averaged across solver calls.
            legacy[tag].append([float((a["video"].float() - b["video"].float()).abs().sum(-1).mean())
                                for a, b in zip(original[0], reads[0])])
            full[tag].append(attention_tv(original, reads).mean(-1).cpu().numpy())
        if i % 16 == 0:
            print(f"Predicted {i} windows", file=sys.stderr, flush=True)
    diagnostics = {tag: {"action_shift": float(np.mean(shifts[tag])),
                         "read_tv": np.mean(legacy[tag], 0).tolist(),
                         "all_solver_tv": np.mean(full[tag], 0, dtype=np.float64).tolist(),
                         "prediction_sha256": prediction_hash(predictions[tag])} for tag in tags}
    return {tag: np.stack([v["prediction"].numpy() for v in result.values()])
            for tag, result in predictions.items()}, diagnostics


def summarize_interventions(rows, pred, diagnostics, seed):
    keys = sorted(rows)
    episodes, times = zip(*keys)
    target = np.stack([rows[k]["target"].numpy() for k in keys])
    anchor = np.stack([rows[k]["anchor"].numpy() for k in keys])
    boot = EpisodeBootstrap(episodes, seed=seed)
    original = window_errors(pred["real"], target)
    hold = window_errors(np.broadcast_to(anchor[:, None], target.shape), target)
    modes = {}
    for tag, actions in pred.items():
        errors = window_errors(actions, target)
        modes[tag] = {**diagnostics[tag], "mse": float(errors["chunk"]["all"].mean()),
                      "horizons": error_report(errors, boot, real=original, hold=hold)}
    report = {**window_metadata(keys, target, anchor), "bootstrap": boot.metadata, "modes": modes,
              "read_tv_note": "legacy first velocity call L1, all_solver_tv is mean half-L1 over calls"}
    arrays = dict(episode=np.asarray(episodes), t=np.asarray(times), true=target, anchor=anchor,
                  pred=np.stack(list(pred.values())), modes=np.asarray(list(pred)))
    return report, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--read-mode", choices=("refresh", "fixed", "reuse"))
    ap.add_argument("--tactile-modes", default=",".join(TACTILE_MODES))
    ap.add_argument("--video-modes", default=",".join(VIDEO_MODES))
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dump", type=Path)
    args = ap.parse_args()
    if any(p and p.exists() for p in (args.json, args.dump)):
        ap.error("Output exists, choose fresh paths")
    tac = [m for m in args.tactile_modes.split(",") if m]
    cam = [m for m in args.video_modes.split(",") if m]
    tags = ["real"] + ["tactile:" + m for m in tac] + ["video:" + m for m in cam]
    if set(tac) - set(TACTILE_MODES) or set(cam) - set(VIDEO_MODES) or len(set(tags)) != len(tags):
        ap.error("Unknown or repeated intervention mode")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = ((torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
           if device.type == "cuda" else None)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    policy = load_policy(ckpt).eval().to(device)
    if args.read_mode:
        policy.model.read_mode = args.read_mode
    tokenizer = FrozenTactileTokenizer(ckpt["tokenizer"]).to(device)
    video = VideoMemory(dim=DIM, raw_dim=RAW_DIM).eval()
    load_video_head(video, ckpt)
    video.to(device)
    with closing(EpisodeDataset(args.cache)) as dataset:
        _, val, test = split_names(ckpt["episodes"])
        groups = held_out_windows(dataset, val if args.split == "val" else test,
                                  args.windows, np.random.default_rng(args.seed), False)
        rows = prepare_windows(dataset, groups, tokenizer, video, args.seed, tac, cam, device)
        donors = {}
        if "donor" in tac + cam:
            if len(rows) < 2:
                ap.error("donor needs at least two windows")
            donors["donor"] = donor_windows(rows, args.seed)
        if "phase_proxy" in tac:
            donors["phase_proxy"] = phase_donors(rows, dataset.samples)
    pred, diagnostics = predict(policy, rows, tags, donors, args.seed, device, amp)
    report, arrays = summarize_interventions(rows, pred, diagnostics, args.seed)
    report.update(ckpt=str(args.ckpt), config_hash=ckpt["config_hash"], seed=args.seed, split=args.split,
                  read_mode=policy.model.read_mode, fusion=policy.model.casr.fusion,
                  donors={name: [[key, mapping[key]] for key in sorted(rows)] for name, mapping in donors.items()})
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if (any(ref[k] != report[k] for k in ("config_hash", "fusion", "read_mode", "seed", "split",
                                             "episode_window_counts"))
                or diagnostics["real"]["prediction_sha256"] != ref["prediction_sha256"]):
            raise ValueError("Real action predictions did not match reference")
        report["reference_matched"] = True
    save_arrays(args.dump, **arrays)
    save_json(args.json, report)


if __name__ == "__main__":
    main()
