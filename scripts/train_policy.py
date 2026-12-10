"""Stage II: train the flow policy with frozen tactile and video conditioning."""

import argparse
import fcntl
import math
import os
from contextlib import ExitStack, contextmanager
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from scripts.train_tactile_vqvae import DS, TactileDecoder, TactileEncoder
from tacloop.data import DEFAULT_CACHE, HORIZON, WINDOW, EpisodeDataset
from tacloop.looped_dit import LoopedFlowTransformer, timestep_embedding
from tacloop.policy import VisuoTactileFlowPolicy
from tacloop.tactile_tokenizer import TemporalVQVAE
from tacloop.video_memory import VideoMemory


DIM = 512
RAW_DIM = 1024
MEM_SHAPE = (512, RAW_DIM)
DEFAULT_TOKENIZER = Path("runs/vqvae_218ep.pt")
DEFAULT_MEMORY = Path("runs/policy_mem")
DEFAULT_OUT = Path("runs/policy_218ep.pt")
POLICY_KWARGS = {"action_dim": 8, "cond_dim": 15, "horizon": HORIZON, "dim": DIM}


class FrozenTactileTokenizer(nn.Module):
    def __init__(self, path):
        super().__init__()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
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
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.rest = ckpt.get("rest")
        self.scale = float(ckpt.get("scale", 1.0))
        self.ck_no_vq = bool(ckpt.get("no_vq", False))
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
        residual = (coarse - self.rest.to(coarse.device)) / self.scale
        features = self.enc(residual.flatten(0, 1))
        if getattr(self, "no_vq", False):
            quantized = self.vq.encoder(features.transpose(1, 2)).transpose(1, 2)
        else:
            _, quantized = self.vq.encode(features)
        quantized = quantized.unflatten(0, (batch, fingers))
        tokens = F.pad(quantized, (0, DIM - quantized.size(-1)))
        tokens = tokens + self.finger_pos[None, :, None, :] + self.time_pos[None, None, :, :]
        return tokens.flatten(1, 2)


class BatchedFlowTransformer(LoopedFlowTransformer):
    """Keep timestep and proprio conditioning on the same batch axis."""

    def forward(self, x_tau, tau, z_tac, mem, state, mem_mask=None, return_readouts=False):
        h = self.in_proj(x_tau)
        t_emb = self.time_mlp(timestep_embedding(tau, self.time_mlp[0].in_features))
        # AdaLNBlock consumes (B, d) and broadcasts it over actions internally.
        t_emb = t_emb + self.cond_proj(state)
        readouts = []
        for loop_idx in range(self.n_loops):
            evidence = self.casr(h, z_tac, mem, mem_mask)
            h = h + evidence
            if return_readouts:
                readouts.append(evidence.detach())
            for block in self.blocks:
                h = block(h, t_emb, loop_idx)
        velocity = self.out_proj(self.out_norm(h))
        return (velocity, readouts) if return_readouts else velocity


def build_policy():
    policy = VisuoTactileFlowPolicy(**POLICY_KWARGS)
    action_dim, cond_dim = POLICY_KWARGS["action_dim"], POLICY_KWARGS["cond_dim"]
    policy.model = BatchedFlowTransformer(action_dim, cond_dim, dim=DIM,
                                             n_loops=POLICY_KWARGS.get('n_loops', 4))
    return policy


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


def batches(dataset, groups, batch_size, shuffle=False):
    # Shuffle episodes while reading compressed image streams in frame order.
    episodes = list(groups)
    if shuffle:
        episodes = [episodes[i] for i in torch.randperm(len(episodes)).tolist()]
    for episode in episodes:
        indices = groups[episode]
        for start in range(0, len(indices), batch_size):
            yield default_collate([
                dataset.sample(index, load_cams=False) for index in indices[start:start + batch_size]
            ])


def batch_loss(policy, tokenizer, cache, dataset, batch, print_shapes=False):
    device = cache.device
    tactile = batch["tactile"].to(device)
    tokens = tokenizer.encode_tactile(tactile)
    if cache.smoke_video:
        memory = cache.model.project(
            torch.randn(len(batch["t"]), cache.model.n_tok, cache.model.raw_dim, device=cache.device))
    else:
        # Online: frozen JEPA -> trainable projection, every step. No disk cache.
        cams = torch.stack([dataset.camera_window(e, int(t))
                            for e, t in zip(batch["episode"], batch["t"])]).to(cache.device)
        memory = cache.model.project(cache.model.encode_pooled(cams))
    proprio, action = batch["proprio"].to(device), batch["action"].to(device)
    with torch.autocast(device.type, dtype=cache.amp_dtype, enabled=cache.amp_dtype is not None):
        loss = policy.compute_loss(action, tokens, memory, proprio)
    if print_shapes:
        print(f"  cams {(1, 2, WINDOW, 3, 256, 256)} per video cache miss", flush=True)
        for name, tensor in (
            ("tactile", tactile), ("proprio", proprio), ("action", action),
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


def save_checkpoint(path, policy, optimizer, scaler, step, args, memory=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as output:
        torch.save({
            "policy": policy.state_dict(),
            "policy_kwargs": POLICY_KWARGS,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "video_head": None if memory is None else {k: v for k, v in memory.state_dict().items() if not k.startswith("jepa.")},
        }, output)
    print(f"saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="episode directory or quoted NPZ glob")
    parser.add_argument("--tok", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mem-cache", type=Path, help=f"video feature directory (default {DEFAULT_MEMORY})")
    parser.add_argument("--out", type=Path, help=f"checkpoint path (default {DEFAULT_OUT})")
    parser.add_argument("--episodes-train", type=int, help="limit to the first N training episodes")
    parser.add_argument("--n_loops", type=int, default=4, help="transformer loop count")
    parser.add_argument("--no_vq", action="store_true", help="use the continuous tactile encoder")
    parser.add_argument("--smoke", action="store_true", help="run 20 steps on two episodes with shape logging")
    args = parser.parse_args()
    if args.smoke:
        args.steps = 20
        if args.tok == DEFAULT_TOKENIZER and not args.tok.exists():
            args.tok = Path("runs/tactile_vqvae.pt")
    if min(args.steps, args.bs, args.lr) <= 0 or (args.episodes_train is not None and args.episodes_train < 1):
        parser.error("steps, bs, lr and episodes-train must be positive")
    if not args.tok.is_file():
        parser.error(f"tokenizer checkpoint not found: {args.tok}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.cuda.reset_peak_memory_stats()
    elif args.smoke:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    smoke_video = args.smoke and device.type == "cpu"
    if args.smoke:
        torch.manual_seed(0)

    with ExitStack() as stack:
        if args.smoke:
            temporary = Path(stack.enter_context(TemporaryDirectory(prefix="tacloop-smoke-")))
            args.out = args.out or temporary / "policy.pt"
            cache_suffix = "smoke-cpu" if smoke_video else "smoke-cuda"
            args.mem_cache = args.mem_cache / cache_suffix if args.mem_cache else temporary / "memory"
        else:
            args.out = args.out or DEFAULT_OUT
            args.mem_cache = args.mem_cache or DEFAULT_MEMORY

        dataset = EpisodeDataset(args.cache)
        stack.callback(dataset.close)
        if args.smoke:
            groups = episode_groups(dataset, range(len(dataset)))
            if len(groups) < 2:
                parser.error("--smoke requires two episodes with complete windows")
            (train_ep, train_indices), (val_ep, val_indices) = list(groups.items())[:2]
            train = {train_ep: train_indices[:2 * args.bs]}
            val = {val_ep: val_indices[:args.bs]}
        else:
            train_indices, val_indices, _ = dataset.split_indices()
            train = episode_groups(dataset, train_indices)
            val = episode_groups(dataset, val_indices)
            if args.episodes_train is not None:
                train = dict(list(train.items())[:args.episodes_train])
        if not train or not val:
            parser.error("training and validation both require complete windows in their episode split")

        print(f"{device} | train {len(train)} episodes / {sum(map(len, train.values()))} decisions"
              f" | val {len(val)} episodes / {sum(map(len, val.values()))} decisions", flush=True)
        print(f"tokenizer {args.tok} | video {'pooled RGB (CPU smoke)' if smoke_video else 'frozen V-JEPA 2'}", flush=True)
        tokenizer = FrozenTactileTokenizer(args.tok).to(device)
        if tokenizer.ck_no_vq != args.no_vq:
            raise SystemExit(f"--no_vq={args.no_vq} but the checkpoint was trained with "
                             f"no_vq={tokenizer.ck_no_vq}")
        tokenizer.no_vq = args.no_vq
        cache = EpisodeMemoryCache(args.mem_cache, device, amp_dtype, smoke_video)
        stack.callback(cache.flush)
        POLICY_KWARGS["n_loops"] = args.n_loops
        policy = build_policy().to(device)
        optimizer = torch.optim.AdamW(
            list(policy.parameters()) + list(cache.model.trainable_parameters()), lr=args.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

        step, running_loss, logged_step = 0, 0.0, 0
        while step < args.steps:
            for batch in batches(dataset, train, args.bs, shuffle=True):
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
                    save_checkpoint(args.out, policy, optimizer, scaler, step, args, memory=cache.model)
                if step == args.steps:
                    break

        if args.smoke:
            print(f"smoke complete | video cache hits {cache.hits}, misses {cache.misses}", flush=True)
        if device.type == "cuda":
            print(f"peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
