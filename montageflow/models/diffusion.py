from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Backbone


@dataclass
class DiffusionConfig:
    channels: int = 16
    length: int = 1000
    num_classes: int = 2
    patch: int = 100
    hidden: int = 768
    depth: int = 12
    heads: int = 12
    mlp_ratio: float = 4.0
    cross_channel: bool = True
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    loss: str = "l1"                      # "l1" or "l2" on the predicted noise
    label_dropout: float = 0.1


class DiffusionModel(nn.Module):
    has_latent = False

    def __init__(self, cfg: DiffusionConfig):
        super().__init__()
        self.cfg = cfg
        self.channels, self.length, self.patch = cfg.channels, cfg.length, cfg.patch
        self.num_patches = cfg.length // cfg.patch
        self.num_classes = cfg.num_classes
        self.net = Backbone(cfg.channels, cfg.length, cfg.patch, cfg.num_classes,
                            hidden=cfg.hidden, depth=cfg.depth, heads=cfg.heads, mlp_ratio=cfg.mlp_ratio,
                            cross_channel=cfg.cross_channel)
        betas = torch.linspace(cfg.beta_start, cfg.beta_end, cfg.timesteps)
        self.register_buffer("betas", betas, persistent=False)
        self.register_buffer("alpha_bar", torch.cumprod(1.0 - betas, dim=0), persistent=False)

    def _patches(self, x):
        return x.reshape(x.shape[0], self.channels, self.num_patches, self.patch)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        x = self._patches(x)
        B = x.shape[0]
        if self.training:
            drop = torch.rand(B, device=x.device) < cfg.label_dropout
            y = torch.where(drop, torch.full_like(y, self.num_classes), y)
        t = torch.randint(0, cfg.timesteps, (B,), device=x.device)
        a = self.alpha_bar[t].view(B, 1, 1, 1)
        eps = torch.randn_like(x)
        x_t = a.sqrt() * x + (1 - a).sqrt() * eps
        eps_hat = self.net(x_t, t.float() / cfg.timesteps, y)
        return F.mse_loss(eps_hat, eps) if cfg.loss == "l2" else (eps_hat - eps).abs().mean()

    def forward(self, x, y):
        return self.loss(x, y)

    @torch.no_grad()
    def sample(self, labels: torch.Tensor, steps: int = 50) -> torch.Tensor:
        """Generate windows for the given labels with deterministic DDIM."""
        cfg = self.cfg
        B, device = labels.shape[0], labels.device
        ts = torch.linspace(cfg.timesteps - 1, 0, steps, device=device).long()
        x = torch.randn(B, self.channels, self.num_patches, self.patch, device=device)
        for i, t in enumerate(ts):
            a_t = self.alpha_bar[t]
            a_prev = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)
            eps = self.net(x, torch.full((B,), float(t) / cfg.timesteps, device=device), labels)
            x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt().clamp_min(1e-8)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x.reshape(B, self.channels, self.length)
