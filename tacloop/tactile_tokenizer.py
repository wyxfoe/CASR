"""Temporal vector quantization and tactile-conditioned video attention."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalVQVAE(nn.Module):
    def __init__(self, in_dim=64, hidden=128, latent=64, n_codes=64, k=3, ema_decay=0.99, commitment=0.25):
        super().__init__()
        if k < 1 or n_codes < 1:
            raise ValueError("k and n_codes must be positive")
        if not 0 <= ema_decay <= 1:
            raise ValueError("ema_decay must be between 0 and 1")

        self.k = k
        self.ema_decay = ema_decay
        self.commitment = commitment
        self.ema_enabled = True

        self.encoder = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, latent, kernel_size=k, stride=k),
        )
        # The wider kernel produces up to k - 1 tail frames for incomplete strides.
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent, hidden, kernel_size=2 * k - 1, stride=k),
            nn.ReLU(),
            nn.Conv1d(hidden, in_dim, kernel_size=3, padding=1),
        )

        codebook = torch.empty(n_codes, latent)
        nn.init.uniform_(codebook, -latent ** -0.5, latent ** -0.5)
        self.register_buffer("codebook", codebook)
        self.register_buffer("ema_count", torch.ones(n_codes))
        self.register_buffer("ema_sum", codebook.clone())

    def set_ema_enabled(self, flag: bool):
        self.ema_enabled = flag

    @torch.no_grad()
    def _quantize(self, z):
        centers = self.codebook
        if centers.dtype in (torch.float16, torch.bfloat16):
            centers = centers.float()
        vectors = z.flatten(0, 1).to(centers.dtype)
        with torch.autocast(device_type=z.device.type, enabled=False):
            # The squared vector norm is common to all codes.
            distances = centers.square().sum(dim=1) - 2 * (vectors @ centers.T)
            indices = distances.argmin(dim=1)
        quantized = F.embedding(indices, self.codebook).view_as(z).to(z.dtype)

        if self.training and self.ema_enabled and indices.numel():
            counts = torch.bincount(indices, minlength=centers.size(0))
            sums = torch.zeros_like(centers).index_add_(0, indices, vectors)
            self.ema_count.lerp_(counts.to(self.ema_count.dtype), 1 - self.ema_decay)
            self.ema_sum.lerp_(sums.to(self.ema_sum.dtype), 1 - self.ema_decay)
            count = self.ema_count.to(centers.dtype).clamp_min(torch.finfo(centers.dtype).tiny)
            updated = self.ema_sum / count.unsqueeze(1)
            self.codebook.copy_(torch.where(counts.unsqueeze(1) > 0, updated, self.codebook))

        return indices.view(z.shape[:2]), quantized

    def _encode(self, x):
        length = x.size(1)
        encoder_input = x.transpose(1, 2)
        if length < self.k:
            encoder_input = F.pad(encoder_input, (0, self.k - length))
        z = self.encoder(encoder_input).transpose(1, 2)[:, :length // self.k]
        codes, quantized = self._quantize(z)
        return codes, quantized + (z - z.detach()), z

    def encode(self, x):
        """Return the code indices and straight-through quantized latents."""
        codes, zq, _ = self._encode(x)
        return codes, zq

    def _decode(self, zq, length):
        if zq.size(1) == 0:
            return self.decoder[-1].bias.expand(zq.size(0), length, -1)
        return self.decoder(zq.transpose(1, 2))[:, :, :length].transpose(1, 2)

    def decode(self, zq):
        """Decode to k frames per latent."""
        return self._decode(zq, zq.size(1) * self.k)

    def forward(self, x):
        codes, zq, z = self._encode(x)
        recon = self._decode(zq, x.size(1))
        recon_loss = F.mse_loss(recon, x, reduction="sum") / max(x.numel(), 1)
        quantization_error = F.mse_loss(z, zq.detach(), reduction="sum") / max(z.numel(), 1)
        return recon, codes, {
            "recon": recon_loss,
            "commit": self.commitment * quantization_error,
            "codebook": quantization_error.detach(),
        }


class VideoMemoryAttention(nn.Module):
    def __init__(self, dim=512, heads=8, mode="cont", n_codes=64, n_select=8, n_mem=64):
        super().__init__()
        if mode not in ("hard", "cont", "query_vq"):
            raise ValueError(f"Unsupported attention mode: {mode!r}")
        if heads < 1 or dim < 1 or dim % heads:
            raise ValueError("dim must be a positive multiple of heads")
        if n_mem < 1 or (mode == "hard" and not 1 <= n_select <= n_mem):
            raise ValueError("n_mem must be positive and hard mode requires 1 <= n_select <= n_mem")

        self.mode = mode
        self.heads = heads
        self.head_dim = dim // heads
        self.n_select = n_select

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        if mode == "query_vq":
            self.code_embed = nn.Embedding(n_codes, dim)
            self.W_qv = nn.Linear(dim, dim)
        else:
            self.tactile_bias = nn.Linear(dim, n_mem, bias=False)
        if mode == "hard":
            self.selection_logits = nn.Parameter(torch.empty(n_codes, n_mem))
            nn.init.normal_(self.selection_logits, std=0.02)

    def _split_heads(self, x):
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def forward(self, action_hidden, video_mem, tactile_feat, code=None, mem_valid_mask=None):
        if self.mode != "cont" and code is None:
            raise ValueError(f"code is required in {self.mode!r} mode")

        tactile_bias = None
        if self.mode == "query_vq":
            action_hidden = action_hidden + self.W_qv(self.code_embed(code)).unsqueeze(1)
        else:
            tactile_bias = self.tactile_bias(tactile_feat)

        if self.mode == "hard":
            scores = self.selection_logits[code]
            if mem_valid_mask is not None:
                scores = scores.masked_fill(~mem_valid_mask, -torch.inf)
                scores = scores.masked_fill(~mem_valid_mask.any(dim=1, keepdim=True), 0)
            slots = scores.topk(self.n_select, dim=1).indices
            video_mem = video_mem.gather(1, slots.unsqueeze(-1).expand(-1, -1, video_mem.size(-1)))
            tactile_bias = tactile_bias.gather(1, slots)
            if mem_valid_mask is not None:
                mem_valid_mask = mem_valid_mask.gather(1, slots)

            # Unit gates in the forward pass and soft selection gradients in the backward pass.
            selected_weights = scores.softmax(dim=1).gather(1, slots)
            gate = 1 + (selected_weights - selected_weights.detach())

        if mem_valid_mask is not None:
            video_mem = video_mem.masked_fill(~mem_valid_mask.unsqueeze(-1), 0)
            valid = mem_valid_mask[:, None, None, :]
            has_memory = valid.any(dim=-1, keepdim=True)

        query = self._split_heads(self.q_proj(action_hidden))
        key = self._split_heads(self.k_proj(video_mem))
        value = self._split_heads(self.v_proj(video_mem))
        if self.mode == "hard":
            value = value * gate[:, None, :, None].to(value.dtype)

        logits = (query @ key.transpose(-1, -2)) * self.head_dim ** -0.5
        if tactile_bias is not None:
            logits = logits + tactile_bias[:, None, None, :]
        if mem_valid_mask is not None:
            logits = logits.masked_fill(~valid, -torch.inf).masked_fill(~has_memory, 0)
        weights = logits.softmax(dim=-1)
        if mem_valid_mask is not None:
            weights = weights.masked_fill(~valid, 0)

        context = (weights @ value).transpose(1, 2).flatten(2)
        output = self.out_proj(context)
        if mem_valid_mask is not None:
            output = output.masked_fill(~has_memory.squeeze(-1), 0)
        return output
