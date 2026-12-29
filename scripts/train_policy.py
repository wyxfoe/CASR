"""Stage II: train the flow policy with frozen tactile and video conditioning."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from itertools import groupby, islice
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_tactile_vqvae import DS, TactileDecoder, TactileEncoder
from tacloop.data import DEFAULT_CACHE, HORIZON, WINDOW, EpisodeDataset
from tacloop.casr import FUSION_MODES
from tacloop.looped_dit import READ_MODES, timestep_embedding
from tacloop.normalization import ACTION_DIM, PROPRIO_DIM, fit_normalization
from tacloop.policy import VisuoTactileFlowPolicy
from tacloop.tactile_tokenizer import TemporalVQVAE
from tacloop.video_memory import JEPA_DIR, VideoMemory


DIM = 512
RAW_DIM = 1024
MEM_SHAPE = (512, RAW_DIM)
DEFAULT_TOKENIZER = Path("runs/vqvae_218ep.pt")
DEFAULT_MEMORY = Path("runs/policy_mem")
DEFAULT_OUT = Path("policy.pt")
POLICY_KWARGS = {"action_dim": ACTION_DIM, "cond_dim": PROPRIO_DIM, "horizon": HORIZON, "dim": DIM}


class FrozenTactileTokenizer(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        vq_state = checkpoint["vq"]
        n_codes, latent = vq_state["codebook"].shape
        hidden, feature_dim, _ = vq_state["encoder.0.weight"].shape
        stride = vq_state["encoder.2.weight"].size(-1)
        self.enc = TactileEncoder(dim=feature_dim)
        self.dec = TactileDecoder(dim=feature_dim)
        self.vq = TemporalVQVAE(
            in_dim=feature_dim, hidden=hidden, latent=latent, n_codes=n_codes, k=stride
        )
        self.enc.load_state_dict(checkpoint["enc"])
        self.dec.load_state_dict(checkpoint["dec"])
        self.vq.load_state_dict(vq_state)
        self.vq.set_ema_enabled(False)

        # Preserve the learned code vectors and use disjoint channels for the two positions.
        time_dim = (DIM - latent) // 4 * 2
        finger_dim = (DIM - latent - time_dim) // 2 * 2
        time = timestep_embedding(torch.arange(WINDOW // stride), time_dim) * 0.02
        finger = timestep_embedding(torch.arange(2), finger_dim) * 0.02
        self.register_buffer("time_pos", F.pad(time, (latent, DIM - latent - time_dim)))
        self.register_buffer(
            "finger_pos", F.pad(finger, (latent + time_dim, DIM - latent - time_dim - finger_dim))
        )
        self.register_buffer("rest", checkpoint.get("rest"))
        self.scale = float(checkpoint.get("scale", 1.0))
        self.no_vq = bool(checkpoint.get("no_vq", False))
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def encode_tactile(self, tactile_batch):
        """Map (B, 2, 32, 224, 128) to finger-major (B, 2 * 8, 512) tokens."""
        batch, fingers, frames, height, width = tactile_batch.shape
        coarse = F.avg_pool2d(tactile_batch.reshape(-1, 1, height, width), DS)
        coarse = coarse.reshape(batch, fingers, frames, *coarse.shape[1:])
        # Stage I removes the mean across fingers at each frame.
        if self.rest is None:
            raise RuntimeError("checkpoint has no rest template: retrain the tokenizer")
        residual = (coarse - self.rest) / self.scale
        features = self.enc(residual.flatten(0, 1))
        if self.no_vq:
            quantized = self.vq.encoder(features.transpose(1, 2)).transpose(1, 2)
        else:
            _, quantized = self.vq.encode(features)
        quantized = quantized.unflatten(0, (batch, fingers))
        tokens = F.pad(quantized, (0, DIM - quantized.size(-1)))
        tokens = tokens + self.finger_pos[None, :, None, :] + self.time_pos[None, None, :, :]
        return tokens.flatten(1, 2)


def build_policy(norm, policy_kwargs):
    # The opt-in S3 policy receives normalized current state in the native FM
    # call, including both measured fingers on Recog. Do not apply FR3 transforms.
    if policy_kwargs.get("architecture") == "adaptive_v1":
        from scripts.adaptive_policy import _assemble
        keys = {"architecture", "task", "mode", "seed"}
        if "ablation" in policy_kwargs:
            from scripts.casr_st.spec import PARENT
            if policy_kwargs["ablation"] not in PARENT:
                raise ValueError("unknown Sections 4.4 and 4.5 ablation")
            keys.add("ablation")
        if norm is not None or set(policy_kwargs) != keys:
            raise ValueError("unexpected adaptive factory inputs")
        if "ablation" not in policy_kwargs:
            return _assemble(policy_kwargs["task"], policy_kwargs["mode"], policy_kwargs["seed"])
        return _assemble(policy_kwargs["task"], policy_kwargs["mode"], policy_kwargs["seed"],
                         ablation=policy_kwargs["ablation"])
    # VisuoTactileFlowPolicy owns the backbone; the old code built a policy and then
    # overwrote policy.model with a second, subtly different class. That is how
    # slot_emb went missing. There is now exactly one construction path.
    return VisuoTactileFlowPolicy(**policy_kwargs, norm=norm)


def load_policy(checkpoint):
    norm = checkpoint.get("norm")
    if norm is None:
        raise ValueError("Policy checkpoint is missing normalization stats ('norm'). "
                         "Retrain with the normalization-enabled trainer.")
    policy = build_policy(norm, checkpoint["policy_kwargs"])
    policy.load_state_dict(checkpoint["policy"], strict=True)
    return policy


def load_video_head(memory, checkpoint):
    missing, unexpected = memory.load_state_dict(checkpoint["video_head"], strict=False)
    head_missing = [key for key in missing if not key.startswith("jepa.")]
    if head_missing or unexpected:
        raise ValueError(f"Invalid checkpoint video head (missing={head_missing}, unexpected={unexpected})")


@contextmanager
def atomic_output(path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            yield output
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_memory(path):
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as archive:
        times, memory = archive["t"], archive["mem"]
    if times.ndim != 1 or memory.shape != (len(times), *MEM_SHAPE) or memory.dtype != np.float16:
        raise ValueError(f"Invalid video memory cache at {path}")
    return dict(zip(times.tolist(), memory))


class EpisodeMemoryCache:
    """Keep one episode's fp16 features in RAM and merge new decisions atomically."""

    def __init__(self, root, device, amp_dtype, smoke_video):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.amp_dtype = amp_dtype
        self.smoke_video = smoke_video
        self.model = VideoMemory(dim=DIM, raw_dim=RAW_DIM).eval()
        self.model.to(device)
        self.path = None
        self.rows = {}
        self.pending = {}
        self.hits = self.misses = 0
        self.frozen_batches = {}
        self.frozen_limit = 0

    @torch.no_grad()
    def _encode(self, cams):
        if self.smoke_video:
            # Exercise the same token axes on CPU using 2-frame, 64x64 RGB pools.
            pooled = F.avg_pool3d(cams[0].transpose(1, 2), (2, 64, 64))
            rgb = pooled.permute(0, 2, 3, 4, 1).reshape(1, MEM_SHAPE[0], 3)
            return rgb.repeat(1, 1, math.ceil(RAW_DIM / 3))[..., :RAW_DIM]

        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            memory = self.model.encode_pooled(cams)
        return memory

    def get(self, episode, times, camera_window):
        path = self.root / f"{episode}.npz"
        if path != self.path:
            self.flush()
            self.rows = read_memory(path)
            self.path = path

        for t in times:
            if t in self.rows or t in self.pending:
                self.hits += 1
                continue
            cams = camera_window(episode, t).unsqueeze(0).to(self.device)
            memory = self._encode(cams)
            if memory.shape != (1, *MEM_SHAPE):
                raise ValueError(f"Unexpected video memory shape {tuple(memory.shape)} for {episode} t={t}")
            self.pending[t] = memory[0].to(device="cpu", dtype=torch.float16).numpy()
            self.misses += 1

        batch = np.stack([self.pending[t] if t in self.pending else self.rows[t] for t in times])
        if len(self.pending) >= 32:
            self.flush()
        return self.model.project(torch.from_numpy(batch).to(self.device, dtype=torch.float32))

    def flush(self):
        if not self.pending:
            return
        directory_fd = os.open(self.root, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            merged = {**self.pending, **read_memory(self.path)}
            times = sorted(merged)
            with atomic_output(self.path) as output:
                np.savez(output, t=np.asarray(times, dtype=np.int64), mem=np.stack([merged[t] for t in times]))
            self.rows = merged
            self.pending.clear()
        finally:
            os.close(directory_fd)


def episode_groups(dataset, indices):
    return {
        episode: list(group)
        for episode, group in groupby(indices, key=lambda index: dataset.samples[index][0])
    }


def batches(dataset, groups, batch_size, shuffle=False, generator=None):
    # Shuffle episodes while reading compressed image streams in frame order.
    episodes = list(groups)
    if shuffle:
        episodes = [episodes[i] for i in torch.randperm(len(episodes), generator=generator).tolist()]
    for episode in episodes:
        indices = groups[episode]
        for start in range(0, len(indices), batch_size):
            yield default_collate([
                dataset.sample(index, load_cams=False) for index in indices[start:start + batch_size]
            ])


def encode_conditioning(tokenizer, video, dataset, batch, device, smoke_video=False, *,
                        frozen_batches=None, frozen_limit=0):
    """Optionally retain frozen, full-precision tensors for repeated batches in this run only."""
    key = None
    if frozen_batches is not None and frozen_limit > 0 and not smoke_video:
        key = tuple(zip(batch["episode"], batch["t"].tolist()))
        if key in frozen_batches:
            tokens, pooled = frozen_batches[key]
            # Re-project every time so gradients and optimizer updates stay live.
            return tokens, video.project(pooled)
    tactile = batch["tactile"].to(device)
    tokens = tokenizer.encode_tactile(tactile)
    if smoke_video:
        pooled = torch.randn(len(batch["t"]), video.n_tok, video.raw_dim, device=device)
    else:
        # Online by default. Cache misses use exactly the same batch and encoder precision.
        cams = torch.stack([dataset.camera_window(e, int(t))
                            for e, t in zip(batch["episode"], batch["t"])]).to(device)
        pooled = video.encode_pooled(cams)
    if key is not None and len(frozen_batches) < frozen_limit:
        frozen_batches[key] = (tokens.detach(), pooled.detach())
    return tokens, video.project(pooled)


def batch_loss(policy, tokenizer, cache, dataset, batch, print_shapes=False):
    device = cache.device
    tokens, memory = encode_conditioning(
        tokenizer, cache.model, dataset, batch, device, cache.smoke_video,
        frozen_batches=cache.frozen_batches, frozen_limit=cache.frozen_limit)
    proprio, action = batch["proprio"].to(device), batch["action"].to(device)
    with torch.autocast(device.type, dtype=cache.amp_dtype, enabled=cache.amp_dtype is not None):
        loss = policy.compute_loss(action, tokens, memory, proprio)
    if print_shapes:
        print(f"  cams {(1, 2, WINDOW, 3, 256, 256)} per video cache miss", flush=True)
        for name, tensor in (
            ("tactile", batch["tactile"]), ("proprio", proprio), ("action", action),
            ("z_tac", tokens), ("mem", memory), ("loss", loss),
        ):
            print(f"  {name} {tuple(tensor.shape)} {tensor.dtype}", flush=True)
    return loss


@torch.no_grad()
def validate(policy, tokenizer, cache, dataset, groups, batch_size, smoke, max_batches=50):
    policy.eval()
    total, count = 0.0, 0
    for bi, batch in enumerate(batches(dataset, groups, batch_size)):
        if bi >= max_batches:
            break   # cap: online JEPA over the full held-out set costs 20-40 min
        loss = batch_loss(policy, tokenizer, cache, dataset, batch, smoke and count == 0)
        size = len(batch["t"])
        total += loss.item() * size
        count += size
    policy.train()
    return total / count


def argument_dict(args):
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def json_hash(value):
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def git_revision():
    """Never fatal: the training box may hold a file copy rather than a checkout.

    Falls back to the COMMIT marker written next to the code, so a run still records
    which revision produced it.
    """
    repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                         stderr=subprocess.DEVNULL).decode().strip()
        diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", "HEAD", "--"],
                                       cwd=repo, stderr=subprocess.DEVNULL)
        revision = {"commit": commit, "dirty": bool(diff)}
        if diff:
            revision["tracked_diff_sha256"] = hashlib.sha256(diff).hexdigest()
        return revision
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        marker = repo / "COMMIT"
        note = marker.read_text().strip().splitlines()[0] if marker.is_file() else "unknown"
        return {"commit": None, "dirty": None, "note": f"not a git checkout; {note}"}


def run_configuration(args, policy_kwargs, dataset, train, val):
    splits = {key: {"episodes": sorted(names)} for key, names
              in zip(("train", "val", "test"), dataset.episode_splits())}
    for split in splits.values():
        split["sha256"] = json_hash(split["episodes"])
    tokenizer_hash = hashlib.sha256()
    with args.tok.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            tokenizer_hash.update(chunk)
    sampling = {
        "shuffle": "episode-level only: torch.randperm over episode ids, then "
                   "sequential in-temporal-order chunks within each episode",
        "generator_seed": "(args.seed + epoch) mod 2**64, independent of the model RNG",
        "batch_size": args.bs,
        "batches_per_epoch": sum(math.ceil(len(v) / args.bs) for v in train.values()),
        "windows_per_episode": {k: len(v) for k, v in sorted(train.items())},
        "first_epoch_order": [
            list(train)[i] for i in torch.randperm(
                len(train), generator=torch.Generator().manual_seed(args.seed)).tolist()
        ],
    }
    return {
        "args": {key: value for key, value in argument_dict(args).items() if key != "name"},
        "policy_kwargs": policy_kwargs,
        "git": git_revision(),
        "splits": splits,
        "used_episodes": {"train": sorted(train), "val": sorted(val)},
        "tokenizer_sha256": tokenizer_hash.hexdigest(),
        "sampling": sampling,
    }


@contextmanager
def lock_run(path):
    path.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another trainer is using {path}") from exc
        yield
    finally:
        os.close(directory_fd)


def existing_run(manifest_path, checkpoint_path, config_hash):
    if not manifest_path.is_file():
        if any(manifest_path.parent.iterdir()):
            raise ValueError(f"{manifest_path.parent} is nonempty and has no manifest; choose a new --name")
        return None, None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("config_hash") != config_hash:
        raise ValueError(f"Config hash mismatch in {manifest_path}; choose a new --name")
    checkpoint = None
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("config_hash") != config_hash:
            raise ValueError(f"Config hash mismatch in {checkpoint_path}; choose a new --name")
    return manifest, checkpoint


def rng_state(device):
    numpy_state = list(np.random.get_state())
    numpy_state[1] = numpy_state[1].tolist()
    return {"torch": torch.get_rng_state(), "numpy": numpy_state, "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    np.random.set_state(tuple(state["numpy"]))
    random.setstate(state["python"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, policy, optimizer, scaler, step, args, *, policy_kwargs,
                    norm, tokenizer, episodes, memory, config_hash, device):
    with atomic_output(path) as output:
        torch.save({
            "policy": policy.state_dict(),
            "policy_kwargs": policy_kwargs,
            "norm": norm,
            "tokenizer": tokenizer,
            "episodes": sorted(episodes),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "args": argument_dict(args),
            "config_hash": config_hash,
            "rng": rng_state(device),
            "video_head": {k: v for k, v in memory.state_dict().items() if not k.startswith("jepa.")},
        }, output)
    print(f"saved {path}", flush=True)


def main():
    start_time = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="episode directory or quoted NPZ glob")
    parser.add_argument("--tok", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mem-cache", type=Path, help=f"video feature directory (default {DEFAULT_MEMORY})")
    parser.add_argument("--name", help="run directory name under runs/ (default: fusion-read_mode-kN-hash)")
    parser.add_argument("--seed", type=int, default=0, help="torch, NumPy and Python seed (default 0)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"checkpoint filename or path inside the run directory (default {DEFAULT_OUT})")
    parser.add_argument("--episodes-train", type=int, help="limit to the first N training episodes")
    parser.add_argument("--frozen-batch-cache", type=int, default=argparse.SUPPRESS,
                        help="keep up to N frozen batches on device for repeated epochs (default off)")
    parser.add_argument("--n_loops", type=int, default=4, help="transformer loop count")
    parser.add_argument("--fusion", default="hybrid", choices=list(FUSION_MODES),
                        help="which tactile relations are active (default hybrid)")
    parser.add_argument("--read_mode", default="refresh", choices=list(READ_MODES),
                        help="how the video-reading query is chosen each loop (default refresh)")
    parser.add_argument("--vq", action="store_true", default=None,
                        help="force the discrete VQ tokenizer (default: take the mode "
                             "recorded in the tokenizer checkpoint; continuous AE unless "
                             "that checkpoint is a VQ one)")
    parser.add_argument("--smoke", action="store_true", help="run 20 steps on two episodes with shape logging")
    args = parser.parse_args()
    if getattr(args, "frozen_batch_cache", 0) < 0:
        parser.error("--frozen-batch-cache must be nonnegative")
    requested_args = argument_dict(args)
    if args.smoke:
        args.steps = 20
        if args.tok == DEFAULT_TOKENIZER and not args.tok.exists():
            args.tok = Path("runs/tactile_vqvae.pt")
    if (min(args.steps, args.bs, args.n_loops) < 1 or not math.isfinite(args.lr) or args.lr <= 0
            or (args.episodes_train is not None and args.episodes_train < 1)):
        parser.error("steps, bs, n_loops, lr and episodes-train must be positive")
    if not 0 <= args.seed < 2 ** 64:
        parser.error("--seed must be a nonnegative 64-bit integer")
    if args.name is not None and (not args.name or Path(args.name).name != args.name or args.name == ".."):
        parser.error("--name must be a single directory name")
    if args.out.name in ("", "..", "manifest.json"):
        parser.error("--out must name a checkpoint inside the run directory")
    requested_out = args.out
    args.out = Path(requested_out.name)
    if not args.tok.is_file():
        parser.error(f"tokenizer checkpoint not found: {args.tok}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.cuda.reset_peak_memory_stats()
    elif args.smoke:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    runtime = {
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "device": str(device), "device_name": (torch.cuda.get_device_name(device)
                                                if device.type == "cuda"
                                                else platform.processor() or platform.machine()),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
        "jepa_dir": JEPA_DIR,
    }
    smoke_video = args.smoke and device.type == "cpu"
    torch.manual_seed(args.seed)
    np.random.seed([args.seed & 0xffffffff, args.seed >> 32])
    random.seed(args.seed)

    with ExitStack() as stack:
        dataset = EpisodeDataset(args.cache)
        stack.callback(dataset.close)
        train_indices, val_indices, _ = dataset.split_indices()
        train = episode_groups(dataset, train_indices)
        val = episode_groups(dataset, val_indices)
        if not train or not val:
            parser.error("training and validation both require complete windows in their episode split")
        if args.smoke:
            train_ep, train_windows = next(iter(train.items()))
            val_ep, val_windows = next(iter(val.items()))
            train = {train_ep: train_windows[:2 * args.bs]}
            val = {val_ep: val_windows[:args.bs]}
        elif args.episodes_train is not None:
            train = dict(list(train.items())[:args.episodes_train])

        policy_kwargs = {**POLICY_KWARGS, "n_loops": args.n_loops,
                         "fusion": args.fusion, "read_mode": args.read_mode}
        config = run_configuration(args, policy_kwargs, dataset, train, val)
        config["runtime"] = runtime
        config_hash = json_hash(config)
        args.name = args.name or f"{args.fusion}-{args.read_mode}-k{args.n_loops}-{config_hash[:12]}"
        run_dir = Path("runs") / args.name
        manifest_path, checkpoint_path = run_dir / "manifest.json", run_dir / args.out
        if requested_out.parent != Path(".") and requested_out.resolve() != checkpoint_path.resolve():
            parser.error(f"--out must point inside {run_dir}")
        print(f"run {args.name} | config_hash={config_hash}", flush=True)
        try:
            stack.enter_context(lock_run(run_dir))
            manifest, resume = existing_run(manifest_path, checkpoint_path, config_hash)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if resume is not None and resume["step"] >= args.steps:
            print(f"{checkpoint_path} already reached step {resume['step']}", flush=True)
            return

        if args.smoke:
            if args.mem_cache is None:
                temporary = Path(stack.enter_context(TemporaryDirectory(prefix="tacloop-smoke-")))
                args.mem_cache = temporary / "memory"
            else:
                args.mem_cache /= "smoke-cpu" if smoke_video else "smoke-cuda"
        else:
            args.mem_cache = args.mem_cache or DEFAULT_MEMORY

        print(f"{device} | train {len(train)} episodes / {sum(map(len, train.values()))} decisions"
              f" | val {len(val)} episodes / {sum(map(len, val.values()))} decisions", flush=True)
        print(f"tokenizer {args.tok} | video {'pooled RGB (CPU smoke)' if smoke_video else 'frozen V-JEPA 2'}", flush=True)
        norm = fit_normalization(dataset) if resume is None else resume["norm"]
        tokenizer_checkpoint = torch.load(args.tok, map_location="cpu", weights_only=True)
        tokenizer = FrozenTactileTokenizer(tokenizer_checkpoint).to(device)
        # The tokenizer checkpoint is the source of truth. --vq only asserts, it does
        # not override: a discrete/continuous mismatch changes the token semantics and
        # must never be resolved silently.
        ckpt_vq = not tokenizer.no_vq
        if args.vq is not None and args.vq != ckpt_vq:
            raise SystemExit(f"--vq={args.vq} but {args.tok} was trained with vq={ckpt_vq}; "
                             f"train a tokenizer in the mode you want instead of relabelling this one")
        print(f"tactile mode {'vq' if ckpt_vq else 'continuous AE'} (from checkpoint)", flush=True)
        cache = EpisodeMemoryCache(args.mem_cache, device, amp_dtype, smoke_video)
        cache.frozen_limit = getattr(args, "frozen_batch_cache", 0)
        stack.callback(cache.flush)
        policy = build_policy(norm, policy_kwargs).to(device)
        optimizer = torch.optim.AdamW(
            list(policy.parameters()) + list(cache.model.trainable_parameters()), lr=args.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

        if manifest is None:
            counts = {"trainable": 0, "frozen": 0}
            for module in (policy, tokenizer, cache.model):
                for parameter in module.parameters():
                    counts["trainable" if parameter.requires_grad else "frozen"] += parameter.numel()
            manifest = {
                "name": args.name, "config_hash": config_hash, "args": requested_args,
                "effective_args": config["args"], "git": config["git"], "splits": config["splits"],
                "sampling": config["sampling"],
                "used_episodes": config["used_episodes"], "tokenizer_sha256": config["tokenizer_sha256"],
                "policy_kwargs": policy_kwargs, "fusion": args.fusion, "read_mode": args.read_mode,
                "n_loops": args.n_loops, "parameters": counts, "seed": args.seed, "start_time": start_time,
                **runtime,
            }
            with atomic_output(manifest_path) as output:
                output.write((json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"))

        step = 0
        if resume is not None:
            policy.load_state_dict(resume["policy"])
            load_video_head(cache.model, resume)
            optimizer.load_state_dict(resume["optimizer"])
            scaler.load_state_dict(resume["scaler"])
            restore_rng(resume["rng"], device)
            step = resume["step"]
            print(f"resuming {checkpoint_path} at step {step}", flush=True)
            del resume

        running_loss, logged_step = 0.0, step
        epoch_batches = sum(math.ceil(len(indices) / args.bs) for indices in train.values())
        while step < args.steps:
            epoch, offset = divmod(step, epoch_batches)
            shuffle = torch.Generator().manual_seed((args.seed + epoch) % 2 ** 64)
            train_batches = batches(dataset, train, args.bs, shuffle=True, generator=shuffle)
            for batch in islice(train_batches, offset, None):
                step += 1
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(policy, tokenizer, cache, dataset, batch, args.smoke and step == 1)
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss_value

                if step % 50 == 0 or (args.smoke and step == args.steps):
                    print(f"step {step} loss {running_loss / (step - logged_step):.6f}", flush=True)
                    running_loss, logged_step = 0.0, step
                if step % 500 == 0 or (args.smoke and step == args.steps):
                    val_loss = validate(policy, tokenizer, cache, dataset, val, args.bs, args.smoke)
                    print(f"step {step} val loss {val_loss:.6f}", flush=True)
                if step % 500 == 0 or step == args.steps:
                    cache.flush()
                    save_checkpoint(checkpoint_path, policy, optimizer, scaler, step, args,
                                    policy_kwargs=policy_kwargs, norm=norm, tokenizer=tokenizer_checkpoint,
                                    episodes=dataset.files, memory=cache.model,
                                    config_hash=config_hash, device=device)
                if step == args.steps:
                    break

        if args.smoke:
            print(f"smoke complete | video cache hits {cache.hits}, misses {cache.misses}", flush=True)
        if cache.frozen_limit:
            print(f"Frozen batches retained {len(cache.frozen_batches)}/{cache.frozen_limit}", flush=True)
        if device.type == "cuda":
            print(f"peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
