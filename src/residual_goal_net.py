"""Symmetric Residual PyTorch Neural Network for Expected-Goal Calibration.

Architecture highlights:
  - Shared-weight team symmetry: the exact same residual network scores the home side
    from vector z_home and the away side from mirrored vector z_away, doubling effective
    training signal while preventing arbitrary home/away overfitting.
  - Zero-initialized output head + residual connection on top of log(lambda_base), so
    every seed starts exactly at the Dixon-Coles statistical baseline and only deviates
    when supported by out-of-sample goal-likelihood evidence.
  - Optional linear skip connection with learnable MLP gate (GatedNet variant).
  - Exact differentiable Dixon-Coles bivariate Poisson negative log-likelihood loss.

Requires PyTorch (`pip install .[gpu]`). Importing this module fails gracefully if
PyTorch is not installed in lightweight CPU-only CI environments.
"""

from __future__ import annotations

import math
from typing import List, Tuple

from src.dixon_coles import DEFAULT_RHO, LAMBDA_MAX, LAMBDA_MIN

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional dependency for CPU-only CI
    torch = None
    nn = None


def dixon_coles_nll_loss(eta_home, eta_away, home_goals, away_goals, rho: float = DEFAULT_RHO):
    """Differentiable Dixon-Coles joint negative log-likelihood loss in PyTorch."""
    if torch is None:
        raise ImportError("PyTorch is required for dixon_coles_nll_loss")
    eta_h = torch.clamp(eta_home, math.log(LAMBDA_MIN), math.log(LAMBDA_MAX))
    eta_a = torch.clamp(eta_away, math.log(LAMBDA_MIN), math.log(LAMBDA_MAX))
    lh, la = torch.exp(eta_h), torch.exp(eta_a)

    log_prob = (
        home_goals * eta_h - lh - torch.lgamma(home_goals + 1.0)
        + away_goals * eta_a - la - torch.lgamma(away_goals + 1.0)
    )
    m00 = (home_goals == 0) & (away_goals == 0)
    m01 = (home_goals == 0) & (away_goals == 1)
    m10 = (home_goals == 1) & (away_goals == 0)
    m11 = (home_goals == 1) & (away_goals == 1)

    corr = torch.ones_like(lh)
    corr = torch.where(m00, 1.0 - lh * la * rho, corr)
    corr = torch.where(m01, 1.0 + lh * rho, corr)
    corr = torch.where(m10, 1.0 + la * rho, corr)
    corr = torch.where(m11, torch.full_like(lh, 1.0 - rho), corr)
    return -torch.mean(log_prob + torch.log(torch.clamp(corr, min=1e-6)))


if nn is not None:

    class SymmetricResidualGoalNet(nn.Module):
        """Shared-weight residual network refining log expected goals."""

        def __init__(
            self,
            in_dim: int,
            hidden: Tuple[int, ...] = (64, 32),
            dropout: float = 0.40,
            use_linear_skip: bool = True,
        ) -> None:
            super().__init__()
            self.use_linear_skip = use_linear_skip
            if use_linear_skip:
                self.linear_skip = nn.Linear(in_dim, 1)
                nn.init.zeros_(self.linear_skip.weight)
                nn.init.zeros_(self.linear_skip.bias)
                self.mlp_scale = nn.Parameter(torch.tensor(0.1))

            layers: List[nn.Module] = []
            prev = in_dim
            for width in hidden:
                layers.extend([nn.Linear(prev, width), nn.LayerNorm(width), nn.SiLU()])
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                prev = width

            head = nn.Linear(prev, 1)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            layers.append(head)
            self.net = nn.Sequential(*layers)

        def forward(self, z_home, z_away, log_base_home, log_base_away):
            delta_h = self.net(z_home).squeeze(-1)
            delta_a = self.net(z_away).squeeze(-1)
            if self.use_linear_skip:
                delta_h = self.linear_skip(z_home).squeeze(-1) + self.mlp_scale * delta_h
                delta_a = self.linear_skip(z_away).squeeze(-1) + self.mlp_scale * delta_a
            return log_base_home + delta_h, log_base_away + delta_a
