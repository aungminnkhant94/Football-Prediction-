"""Dixon-Coles bivariate Poisson score-grid & negative log-likelihood primitives.

Implements the low-score correlation adjustment introduced by Dixon & Coles (1997)
to convert expected home/away goal intensities (lambda_home, lambda_away) into
calibrated match-outcome (1X2), total-goals (Over/Under 2.5), and Both-Teams-To-Score
(BTTS) probability distributions.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

LAMBDA_MIN = 0.30
LAMBDA_MAX = 5.00
DEFAULT_RHO = -0.13
MAX_GOALS = 10

_GOAL_RANGE = np.arange(MAX_GOALS + 1, dtype=float)
_GOAL_FACT = np.array([math.factorial(k) for k in range(MAX_GOALS + 1)], dtype=float)
_TOTAL_GRID = _GOAL_RANGE[:, None] + _GOAL_RANGE[None, :]
_UNDER_25_MASK = _TOTAL_GRID <= 2
_BTTS_MASK = (_GOAL_RANGE[:, None] > 0) & (_GOAL_RANGE[None, :] > 0)


def clamp_lambda(value: float) -> float:
    """Keep expected goal intensities within physically stable bounds."""
    return max(LAMBDA_MIN, min(LAMBDA_MAX, float(value)))


def score_matrix(lambda_home: float, lambda_away: float, rho: float = DEFAULT_RHO) -> np.ndarray:
    """Return normalized (MAX_GOALS+1)x(MAX_GOALS+1) joint scoreline probability matrix."""
    lh = clamp_lambda(lambda_home)
    la = clamp_lambda(lambda_away)

    p_home = np.exp(-lh) * np.power(lh, _GOAL_RANGE) / _GOAL_FACT
    p_away = np.exp(-la) * np.power(la, _GOAL_RANGE) / _GOAL_FACT
    mat = np.outer(p_home, p_away)

    # Dixon-Coles low-score dependence correction on (0,0), (0,1), (1,0), (1,1)
    mat[0, 0] *= max(0.0, 1.0 - lh * la * rho)
    mat[0, 1] *= max(0.0, 1.0 + lh * rho)
    mat[1, 0] *= max(0.0, 1.0 + la * rho)
    mat[1, 1] *= max(0.0, 1.0 - rho)

    total = float(mat.sum())
    if total <= 0.0:
        raise ValueError("Invalid Dixon-Coles matrix sum")
    return mat / total


def market_probabilities(lambda_home: float, lambda_away: float, rho: float = DEFAULT_RHO) -> Dict[str, float]:
    """Derive 1X2, Over/Under 2.5, and BTTS probabilities from expected goals."""
    mat = score_matrix(lambda_home, lambda_away, rho=rho)
    p_home_win = float(np.sum(np.tril(mat, -1)))
    p_draw = float(np.sum(np.diag(mat)))
    p_away_win = float(np.sum(np.triu(mat, 1)))
    p_under_25 = float(mat[_UNDER_25_MASK].sum())
    p_btts_yes = float(mat[_BTTS_MASK].sum())
    return {
        "home_win": p_home_win,
        "draw": p_draw,
        "away_win": p_away_win,
        "over_25": 1.0 - p_under_25,
        "under_25": p_under_25,
        "btts_yes": p_btts_yes,
        "btts_no": 1.0 - p_btts_yes,
    }


def goal_nll(home_goals: int, away_goals: int, lambda_home: float, lambda_away: float, rho: float = DEFAULT_RHO) -> float:
    """Exact Dixon-Coles joint goal negative log-likelihood for one match."""
    lh = clamp_lambda(lambda_home)
    la = clamp_lambda(lambda_away)
    base = (
        home_goals * math.log(lh) - lh - math.lgamma(home_goals + 1)
        + away_goals * math.log(la) - la - math.lgamma(away_goals + 1)
    )
    corr = 1.0
    if home_goals == 0 and away_goals == 0:
        corr = 1.0 - lh * la * rho
    elif home_goals == 0 and away_goals == 1:
        corr = 1.0 + lh * rho
    elif home_goals == 1 and away_goals == 0:
        corr = 1.0 + la * rho
    elif home_goals == 1 and away_goals == 1:
        corr = 1.0 - rho
    return -(base + math.log(max(corr, 1e-6)))
