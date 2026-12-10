"""Stage I: pretrain the temporal tactile VQ-VAE.

Per finger: gel RGB history -> spatial encoder -> temporal VQ-VAE -> reconstruction
of a downsampled gel image plus its temporal difference. The tokenizer is frozen
after this stage and only supplies code embeddings to CASR.

Reconstruction target is the 8x downsampled gel image (28x16) rather than 224x128:
the pixel-level detail of a 44x-JPEG-compressed gel frame is not what carries
contact information, and the coarse map keeps the tokenizer trainable in minutes.
"""

import argparse
import glob
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tacloop.tactile_tokenizer import TemporalVQVAE

DS = 8          # spatial downsample factor (224/8=28, 128/8=16)
IMG_H, IMG_W = 224 // DS, 128 // DS
FLAT = IMG_H * IMG_W


class TactileEncoder(nn.Module):
    """(B,T,1,H,W) -> (B,T,d) per-frame features."""

    def __init__(self, dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.proj = nn.Linear(64 * (IMG_H // 4) * (IMG_W // 4), dim)

    def forward(self, x):
        B, T = x.shape[:2]
        h = self.net(x.reshape(B * T, 1, *x.shape[-2:]))
        return self.proj(h.flatten(1)).reshape(B, T, -1)


class TactileDecoder(nn.Module):
    """(B,T,d) -> (B,T,1,28,16) coarse gel image."""

    def __init__(self, dim=64):
        super().__init__()
        self.proj = nn.Linear(dim, 32 * IMG_H * IMG_W)
        self.net = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 1, 3, 1, 1),
        )

    def forward(self, x):
        B, T = x.shape[:2]
        h = self.proj(x).reshape(B * T, 32, IMG_H, IMG_W)
        return self.net(h).reshape(B, T, 1, IMG_H, IMG_W)


def load_windows(files, window, dec, span=8):
    """Yield (B, 2, T, 1, 28, 16) coarse gel windows + their temporal differences."""
    for f in files:
        d = np.load(f)
        tac = d["tactile"]                       # (n,2,224,128)
        n = len(tac)
        ts = np.arange(window - 1, n - span, dec)
        if len(ts) == 0:
            continue
        coarse = tac.reshape(n, 2, IMG_H, DS, IMG_W, DS).astype(np.float32).mean((3, 5)) / 255.0
        for t in ts:
            idx = t - np.arange(window - 1, -1, -1)
            w = np.transpose(coarse[idx], (1, 0, 2, 3))[..., None, :, :]
            yield w, float(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/home/sia/Workspace/IROS2027/tac-loop/work/d1/cache/ep*.npz")
    ap.add_argument("--out", default="runs/tactile_vqvae.pt")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--dec", type=int, default=16)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--codes", type=int, default=64)
    ap.add_argument("--lambda_diff", type=float, default=1.0)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--no_vq", action="store_true", help="continuous AE, no quantisation")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(glob.glob(args.cache))
    print(f"{len(files)} episodes -> {dev}", flush=True)

    enc = TactileEncoder().to(dev)
    dec_net = TactileDecoder().to(dev)
    vq = TemporalVQVAE(in_dim=64, hidden=128, latent=64, n_codes=args.codes, k=4).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec_net.parameters()) + list(vq.parameters()),
                            lr=args.lr, weight_decay=0.01)

    from tacloop.splits import split_files
    train_files, val_files, _ = split_files(args.cache)
    train_set, val_set = set(train_files), set(val_files)
    print(f"split: {len(train_files)} train / {len(val_files)} val episodes", flush=True)

    coarse_all, idx_tr, idx_va = [], [], []
    for fi, f in enumerate(files):
        d = np.load(f)
        tac = d["tactile"]
        n = len(tac)
        coarse_all.append(tac.reshape(n, 2, IMG_H, DS, IMG_W, DS).astype(np.float32).mean((3, 5)) / 255.0)
        bucket = idx_tr if f in train_set else (idx_va if f in val_set else None)
        if bucket is None:
            continue
        for t in range(args.window - 1, n - 8, args.dec):
            bucket.append((fi, t))
    print(f"{len(idx_tr)} train windows / {len(idx_va)} val windows", flush=True)

    # Subtract a GLOBAL rest template, not each window's own temporal mean.
    # A window mean makes any deformation sustained across the whole window
    # contribute exactly zero, so a steady grasp is indistinguishable from an
    # unloaded gel. The template removes only the static dot pattern.
    train_fis = sorted({fi for fi, _ in idx_tr})
    _st = np.concatenate([coarse_all[fi] for fi in train_fis], 0)
    _m = _st.mean(0, keepdims=True)                              # (1,2,28,16)
    REST = torch.from_numpy(_m).view(1, 2, 1, 1, *_m.shape[-2:])  # finger axis explicit
    SCALE = float(np.std(_st - _m)) + 1e-6
    print(f"rest template built from {len(train_fis)} train episodes, scale {SCALE:.5f}", flush=True)

    class WinDS(torch.utils.data.Dataset):
        def __init__(self, index):
            self.index = index

        def __len__(self):
            return len(self.index)

        def __getitem__(self, i):
            fi, t = self.index[i]
            w = coarse_all[fi][t - args.window + 1:t + 1]          # (T,2,28,16)
            w = np.transpose(w, (1, 0, 2, 3))[..., None, :, :]     # (2,T,1,28,16)
            return torch.from_numpy(w.copy())

    it = torch.utils.data.DataLoader(WinDS(idx_tr), batch_size=args.bs, shuffle=True,
                                     drop_last=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(WinDS(idx_va), batch_size=args.bs,
                                             shuffle=False, drop_last=False, num_workers=2)
    print(f"{len(it)} batches/epoch", flush=True)

    @torch.no_grad()
    def validate(max_batches=40):
        was = vq.training
        vq.eval(); enc.eval(); dec_net.eval()
        acc = dict(rec=0., rec_base=0., diff=0., zero_diff=0., pred_diff=0.)
        n_rec = n_diff = 0
        codes = []
        for bi, x in enumerate(val_loader):
            if bi >= max_batches:
                break
            x = x.to(dev)
            x = (x - REST.to(dev)) / SCALE
            x = x.reshape(-1, *x.shape[2:])
            feat = enc(x)
            if args.no_vq:
                z = vq.encoder(feat.transpose(1, 2)).transpose(1, 2)
                feat_rec = vq.decode(z); c = torch.zeros(feat.shape[0], z.shape[1], dtype=torch.long)
            else:
                feat_rec, c, _ = vq(feat)
            rec = dec_net(feat_rec)
            tgt = x.squeeze(2)
            d_rec = (rec[:, 1:] - rec[:, :-1]).squeeze(2)
            d_tgt = tgt[:, 1:] - tgt[:, :-1]
            acc["rec"] += (rec.squeeze(2) - tgt).square().sum().item()
            acc["rec_base"] += tgt.square().sum().item()
            acc["diff"] += (d_rec - d_tgt).square().sum().item()
            acc["zero_diff"] += d_tgt.square().sum().item()
            acc["pred_diff"] += d_rec.square().sum().item()
            n_rec += tgt.numel(); n_diff += d_tgt.numel()
            codes.append(c.reshape(-1))
        vq.train(was); enc.train(); dec_net.train()
        used = int(torch.unique(torch.cat(codes)).numel())
        return {k: (acc[k] / n_rec if k in ("rec", "rec_base") else acc[k] / max(n_diff, 1))
                for k in acc} | {"codes": used}

    step, usage_hist = 0, []
    while step < args.steps:
        for x in it:
            x = x.to(dev)                                     # (B,2,T,1,28,16)
            # The gel image is dominated by the static dot pattern (spatial std 0.062
            # vs temporal std 0.011). Reconstruct only the dynamic residual, otherwise
            # the static part is fitted for free and the codebook collapses.
            x = (x - REST.to(dev)) / SCALE
            x = x.reshape(-1, *x.shape[2:])                   # (B*2,T,1,28,16)
            feat = enc(x)                                     # (B*2,T,64)
            if args.no_vq:
                z = vq.encoder(feat.transpose(1, 2)).transpose(1, 2)
                feat_rec = vq.decode(z)
                codes = torch.zeros(feat.shape[0], z.shape[1], dtype=torch.long, device=feat.device)
                vqloss = {"recon": torch.zeros((), device=feat.device),
                          "commit": torch.zeros((), device=feat.device)}
            else:
                feat_rec, codes, vqloss = vq(feat)   # one quantisation per batch
            rec = dec_net(feat_rec)              # (B*2,T,1,28,16)
            tgt = x.squeeze(2)                                # (B*2,T,28,16)

            l_rec = F.mse_loss(rec.squeeze(2), tgt)
            d_rec = (rec[:, 1:] - rec[:, :-1]).squeeze(2)
            d_tgt = (tgt[:, 1:] - tgt[:, :-1])
            l_diff = F.mse_loss(d_rec, d_tgt)
            # codebook term is already detached; log it, do not optimise it
            loss = l_rec + args.lambda_diff * l_diff + vqloss["recon"] + vqloss["commit"]

            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec_net.parameters()) + list(vq.parameters()), 1.0)
            opt.step(); step += 1

            if step % 100 == 0:
                uniq = len(torch.unique(codes))
                usage_hist.append(uniq)
                print(f"step {step} loss {loss.item():.4f} rec {l_rec.item():.4f} "
                      f"diff {l_diff.item():.4f} zero_diff {d_tgt.square().mean().item():.4f} "
                      f"rec_base {tgt.square().mean().item():.4f} "
                      f"codes_used {uniq}/{args.codes}", flush=True)
            if step % args.val_every == 0:
                m = validate()
                print(f"  VAL step {step} rec {m['rec']:.5f} (base {m['rec_base']:.5f}) "
                      f"diff {m['diff']:.5f} (zero {m['zero_diff']:.5f}, "
                      f"R2 {1 - m['diff'] / max(m['zero_diff'], 1e-9):+.3f}) "
                      f"pred_diff {m['pred_diff']:.5f} codes {m['codes']}/{args.codes}", flush=True)
            if step >= args.steps:
                break

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"enc": enc.state_dict(), "dec": dec_net.state_dict(), "vq": vq.state_dict(),
                "rest": REST, "scale": SCALE, "no_vq": bool(args.no_vq),
                "window": args.window, "args": vars(args)}, args.out)
    print("saved", args.out, "mean codes used", float(np.mean(usage_hist[-10:])), flush=True)


if __name__ == "__main__":
    main()
