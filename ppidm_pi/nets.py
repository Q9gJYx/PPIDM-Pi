"""Score network and three-bin classifier.

**The manuscript specifies no architecture.** There is no architecture table, no
channel width, no attention description and no timestep-embedding description
anywhere in it. The only architectural statement is the symbol s_theta(x_t, t, y),
a label- and time-conditioned score network, and h(x), a three-bin classifier.

Everything in this module is therefore an implementation choice, deliberately
small, made so the demo runs on a CPU in a few minutes. Nothing here should be
read as part of the method, and nothing here is claimed by the paper. Swap it for
any module with the same signature.

The score parameterization is worth one note. The network emits a raw field which
is divided by sigma_t to form s_theta. This is the usual numerically stable
choice: it keeps the target of the denoising-score-matching loss order one across
the whole schedule, and it is exactly equivalent to emitting the score directly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal features of continuous diffusion time."""

    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 or dim < 4:
            raise ValueError("time embedding dim must be even and at least 4")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
        args = t.reshape(-1, 1) * freqs.reshape(1, -1) * 1000.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConditionedBlock(nn.Module):
    """Residual 1-D convolution block with FiLM conditioning on time and label."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8):
        super().__init__()
        g_in = math.gcd(groups, in_ch)
        g_out = math.gcd(groups, out_ch)
        self.norm1 = nn.GroupNorm(g_in, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(g_out, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class ScoreNet1d(nn.Module):
    """s_theta(x_t, t, y): a compact conditioned 1-D U-Net.

    Args:
        in_channels: ECG leads. 12 for the manuscript's representation.
        base_channels: Width of the first stage. Small by default so the demo is
            fast; nothing in the paper fixes it.
        channel_mults: Per-stage width multipliers.
        num_classes: Concentration bins. Three throughout the manuscript.
        cond_dim: Width of the shared time-and-label conditioning vector.

    Returns from ``forward`` a score of the same shape as the input.
    """

    def __init__(self, in_channels: int = 12, base_channels: int = 32,
                 channel_mults=(1, 2, 4), num_classes: int = 3, cond_dim: int = 128):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(cond_dim),
            nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.label_embed = nn.Embedding(num_classes, cond_dim)

        chans = [base_channels * m for m in channel_mults]
        self.stem = nn.Conv1d(in_channels, base_channels, 3, padding=1)

        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        ch = base_channels
        for out_ch in chans:
            self.down.append(ConditionedBlock(ch, out_ch, cond_dim))
            self.pool.append(nn.Conv1d(out_ch, out_ch, 3, stride=2, padding=1))
            ch = out_ch

        self.mid = ConditionedBlock(ch, ch, cond_dim)

        self.up = nn.ModuleList()
        self.unpool = nn.ModuleList()
        for out_ch in reversed(chans):
            self.unpool.append(nn.ConvTranspose1d(ch, out_ch, 4, stride=2, padding=1))
            self.up.append(ConditionedBlock(out_ch * 2, out_ch, cond_dim))
            ch = out_ch

        self.out_norm = nn.GroupNorm(math.gcd(8, ch), ch)
        self.out = nn.Conv1d(ch, in_channels, 3, padding=1)
        # Start at an exactly zero score, so the first Tweedie reconstruction is
        # the identity rather than noise. Conv1d always allocates a bias here, but
        # the attribute is typed as optional.
        nn.init.zeros_(self.out.weight)
        if self.out.bias is not None:
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor,
                sigma: torch.Tensor | None = None) -> torch.Tensor:
        cond = self.time_embed(t) + self.label_embed(y)
        h = self.stem(x)
        skips = []
        for block, pool in zip(self.down, self.pool, strict=True):
            h = block(h, cond)
            skips.append(h)
            h = pool(h)
        h = self.mid(h, cond)
        for unpool, block in zip(self.unpool, self.up, strict=True):
            h = unpool(h)
            s = skips.pop()
            if h.shape[-1] != s.shape[-1]:
                h = F.pad(h, (0, s.shape[-1] - h.shape[-1]))
            h = block(torch.cat([h, s], dim=1), cond)
        raw = self.out(F.silu(self.out_norm(h)))
        if sigma is None:
            return raw
        return raw / sigma


class BinClassifier1d(nn.Module):
    """h(x): the fixed three-bin classifier of the selective-prediction rule.

    Selective prediction never retrains this. Every score in tab:selective-full
    abstains on the output of the same frozen predictor, so the three scores
    "differ only in what they abstain on."
    """

    def __init__(self, in_channels: int = 12, base_channels: int = 32,
                 num_classes: int = 3, depth: int = 3):
        super().__init__()
        layers = []
        ch = in_channels
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            layers += [nn.Conv1d(ch, out_ch, 5, stride=2, padding=2),
                       nn.GroupNorm(math.gcd(8, out_ch), out_ch),
                       nn.SiLU()]
            ch = out_ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).mean(dim=-1)
        return self.head(h)
