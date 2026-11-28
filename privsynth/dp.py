"""Differential Privacy (DP-SGD) training and Rényi Differential Privacy (RDP) accounting.

Implements:
  1. Exact Subsampled Gaussian Mechanism RDP accountant (Mironov 2017 / Mironov et al. 2019)
     and RDP-to-(epsilon, delta)-DP conversion (Balle et al. 2020).
  2. DPDiffusionGen: Custom Tabular Diffusion Baseline trained with per-sample gradient
     clipping (L2 norm <= max_grad_norm) and calibrated Gaussian noise (noise_multiplier).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.special import gammaln, logsumexp

from .data import Enc

DEFAULT_ORDERS = (
    1.5, 1.75, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 128, 256, 512
)


def _log_comb(n: int, k: int) -> float:
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def compute_rdp_subsampled_gaussian(
    q: float,
    noise_multiplier: float,
    steps: int,
    orders: tuple[float, ...] = DEFAULT_ORDERS,
) -> list[float]:
    """Compute total RDP epsilon at each order alpha for *steps* of subsampled Gaussian DP-SGD."""
    if not (0.0 < q <= 1.0):
        raise ValueError(f"sample_rate q must be in (0, 1], got {q}")
    if noise_multiplier <= 0.0:
        raise ValueError(f"noise_multiplier must be > 0, got {noise_multiplier}")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    if steps == 0:
        return [0.0 for _ in orders]

    sigma2 = noise_multiplier ** 2
    rdp_per_step: list[float] = []

    for alpha in orders:
        if alpha <= 1.0:
            raise ValueError(f"RDP order alpha must be > 1, got {alpha}")
        if q == 1.0:
            rdp_per_step.append(alpha / (2.0 * sigma2))
            continue

        # Integer ceiling interpolation for fractional orders; exact binomial expansion for integers.
        alpha_int = int(math.ceil(alpha))
        terms = []
        for k in range(alpha_int + 1):
            log_binom = _log_comb(alpha_int, k)
            log_q = k * math.log(q) + (alpha_int - k) * math.log(1.0 - q)
            log_mgf = (k * (k - 1)) / (2.0 * sigma2)
            terms.append(log_binom + log_q + log_mgf)
        eps_alpha = float(logsumexp(terms)) / (alpha_int - 1)
        rdp_per_step.append(max(0.0, eps_alpha))

    return [steps * r for r in rdp_per_step]


def rdp_to_dp(
    orders: tuple[float, ...],
    rdp: list[float],
    delta: float,
) -> tuple[float, float]:
    """Convert a list of (order, rdp_eps) values to (epsilon, optimal_alpha) at target *delta*.

    Uses Balle et al. (2020) bound:
        eps = min_alpha [ rdp(alpha) + log((alpha - 1) / alpha) - (log(delta) + log(alpha)) / (alpha - 1) ]
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if len(orders) != len(rdp):
        raise ValueError("orders and rdp must have the same length.")

    log_delta = math.log(delta)
    best_eps = float("inf")
    best_alpha = orders[0]

    for alpha, r in zip(orders, rdp):
        if alpha <= 1.0:
            continue
        eps = r + math.log((alpha - 1.0) / alpha) - (log_delta + math.log(alpha)) / (alpha - 1.0)
        if eps < best_eps:
            best_eps = eps
            best_alpha = alpha

    return max(0.0, float(best_eps)), float(best_alpha)


def account_dp_sgd(
    sample_rate: float,
    noise_multiplier: float,
    steps: int,
    delta: float = 1e-5,
    orders: tuple[float, ...] = DEFAULT_ORDERS,
) -> dict[str, float | int]:
    """Compute verified (epsilon, delta) privacy budget for DP-SGD."""
    rdp = compute_rdp_subsampled_gaussian(sample_rate, noise_multiplier, steps, orders=orders)
    epsilon, optimal_alpha = rdp_to_dp(orders, rdp, delta)
    return {
        "epsilon": round(epsilon, 6),
        "delta": float(delta),
        "noise_multiplier": float(noise_multiplier),
        "steps": int(steps),
        "sample_rate": float(sample_rate),
        "optimal_alpha": float(optimal_alpha),
    }


class DPDiffusionGen:
    """Custom Tabular Diffusion Baseline trained with DP-SGD (per-sample clipping + Gaussian noise)."""

    def __init__(
        self,
        epochs: int = 20,
        T: int = 100,
        hidden: int = 128,
        lr: float = 1e-3,
        batch_size: int = 128,
        noise_multiplier: float = 1.1,
        max_grad_norm: float = 1.0,
        delta: float = 1e-5,
        device: str | None = None,
    ):
        self.e = epochs
        self.T = T
        self.h = hidden
        self.lr = lr
        self.bs = batch_size
        self.noise_multiplier = float(noise_multiplier)
        self.max_grad_norm = float(max_grad_norm)
        self.delta = float(delta)
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._steps_taken = 0
        self._n_samples = 0
        self._effective_batch_size = 0
        self._accountant: dict[str, float | int] | None = None

    def fit(self, df, cats):
        self.enc = Enc(df, cats)
        X = torch.tensor(self.enc(df), dtype=torch.float32, device=self.dev)
        n = len(X)
        d = X.shape[1]
        bs = min(self.bs, n)
        self._n_samples = n
        self._effective_batch_size = bs

        b = torch.linspace(1e-4, 0.02, self.T, device=self.dev)
        self.b = b
        self.ab = torch.cumprod(1 - b, 0)
        self.net = nn.Sequential(
            nn.Linear(d + 1, self.h),
            nn.SiLU(),
            nn.Linear(self.h, self.h),
            nn.SiLU(),
            nn.Linear(self.h, self.h),
            nn.SiLU(),
            nn.Linear(self.h, d),
        ).to(self.dev)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        params = list(self.net.parameters())
        steps = 0

        for _ in range(self.e):
            perm = torch.randperm(n, device=self.dev)
            for idx in perm.split(bs):
                if len(idx) == 0:
                    continue
                x0 = X[idx]
                t = torch.randint(0, self.T, (len(idx),), device=self.dev)
                eps = torch.randn_like(x0)
                a = self.ab[t][:, None]
                xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
                inp = torch.cat([xt, t[:, None] / self.T], 1)

                # Per-sample gradient clipping for exact L2 sensitivity <= max_grad_norm
                accum = [torch.zeros_like(p) for p in params]
                for row_i in range(len(idx)):
                    opt.zero_grad(set_to_none=True)
                    pred_i = self.net(inp[row_i : row_i + 1])
                    loss_i = ((pred_i - eps[row_i : row_i + 1]) ** 2).mean()
                    loss_i.backward()

                    sq_norm = sum((p.grad.detach() ** 2).sum() for p in params if p.grad is not None)
                    norm = torch.sqrt(sq_norm + 1e-12)
                    scale = torch.clamp(self.max_grad_norm / norm, max=1.0)
                    for p_idx, p in enumerate(params):
                        if p.grad is not None:
                            accum[p_idx].add_(p.grad.detach() * scale)

                opt.zero_grad(set_to_none=True)
                batch_len = float(len(idx))
                noise_std = self.noise_multiplier * self.max_grad_norm
                for p_idx, p in enumerate(params):
                    noise = torch.randn_like(p) * noise_std
                    p.grad = (accum[p_idx] + noise) / batch_len
                opt.step()
                steps += 1

        self._steps_taken = steps
        q = bs / max(1, n)
        self._accountant = account_dp_sgd(
            sample_rate=q,
            noise_multiplier=self.noise_multiplier,
            steps=steps,
            delta=self.delta,
        )
        self._accountant["max_grad_norm"] = self.max_grad_norm
        return self

    def privacy_spent(self) -> dict[str, Any]:
        if self._accountant is None:
            raise RuntimeError("DPDiffusionGen must be fitted before querying privacy_spent().")
        return dict(self._accountant)

    @torch.no_grad()
    def sample(self, n: int):
        x = torch.randn(n, self.net[0].in_features - 1, device=self.dev)
        for t in reversed(range(self.T)):
            eps = self.net(torch.cat([x, torch.full((n, 1), t / self.T, device=self.dev)], 1))
            x = (x - self.b[t] / (1 - self.ab[t]).sqrt() * eps) / (1 - self.b[t]).sqrt()
            if t > 0:
                x = x + self.b[t].sqrt() * torch.randn_like(x)
        return self.enc.decode(x.cpu().numpy())
