"""Proper scoring rules and market-gap calibration metrics.

Evaluates probabilistic forecasts using:
  - 1X2 Multi-class Log-Loss and Brier Score
  - Over/Under 2.5 Binary Log-Loss and Brier Score
  - Joint Dixon-Coles Goal Negative Log-Likelihood (Goal NLL)
  - Relative Gap Closed (%) between Baseline (0%) and Sharp Closing Market (100%)
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

from src.dixon_coles import goal_nll, market_probabilities


def gap_closed_pct(model_loss: float, baseline_loss: float, market_loss: float) -> float:
    """Measure % of the accuracy gap closed from Baseline (0%) to Market Ceiling (100%).

    Higher is better:
      -   0.0% = Baseline performance
      -  50.0% = Closed half the error gap toward sharp closing market odds
      - 100.0% = Matched sharp closing market probability calibration
    """
    denom = baseline_loss - market_loss
    if abs(denom) < 1e-12:
        return 0.0
    return round(100.0 * (baseline_loss - model_loss) / denom, 1)


def log_blend_lambdas(
    lh_a: float, la_a: float, lh_b: float, la_b: float, weight_a: float = 0.5
) -> Tuple[float, float]:
    """Geometric (log-space) ensemble blend of two expected-goal forecasts."""
    w_b = 1.0 - weight_a
    blended_h = math.exp(weight_a * math.log(lh_a) + w_b * math.log(lh_b))
    blended_a = math.exp(weight_a * math.log(la_a) + w_b * math.log(la_b))
    return blended_h, blended_a


def evaluate_predictions(records: Iterable[Dict]) -> Dict[str, float]:
    """Evaluate a sequence of match prediction dicts against actual scores.

    Each record requires: home_goals, away_goals, lambda_home, lambda_away.
    """
    eps = 1e-6
    n = 0
    ll_1x2 = brier_1x2 = ll_ou25 = brier_ou25 = total_goal_nll = 0.0
    pred_goals = actual_goals = 0.0
    hits_1x2 = hits_ou25 = 0

    for r in records:
        hg = int(r["home_goals"])
        ag = int(r["away_goals"])
        lh = float(r["lambda_home"])
        la = float(r["lambda_away"])

        probs = market_probabilities(lh, la)
        ph, pd, pa = probs["home_win"], probs["draw"], probs["away_win"]
        po = max(eps, min(1.0 - eps, probs["over_25"]))

        yh = 1.0 if hg > ag else 0.0
        yd = 1.0 if hg == ag else 0.0
        ya = 1.0 if hg < ag else 0.0
        yo = 1.0 if (hg + ag) > 2 else 0.0

        p_true = max(eps, ph if yh else (pd if yd else pa))
        ll_1x2 += -math.log(p_true)
        brier_1x2 += (ph - yh) ** 2 + (pd - yd) ** 2 + (pa - ya) ** 2
        ll_ou25 += -(yo * math.log(po) + (1.0 - yo) * math.log(1.0 - po))
        brier_ou25 += (po - yo) ** 2
        total_goal_nll += goal_nll(hg, ag, lh, la)

        pred_label = 0 if (ph >= pd and ph >= pa) else (1 if pd >= pa else 2)
        true_label = 0 if hg > ag else (1 if hg == ag else 2)
        hits_1x2 += int(pred_label == true_label)
        hits_ou25 += int((po >= 0.5) == (yo == 1.0))

        pred_goals += lh + la
        actual_goals += hg + ag
        n += 1

    if n == 0:
        raise ValueError("Cannot evaluate empty prediction set")

    return {
        "matches": n,
        "goal_nll": round(total_goal_nll / n, 5),
        "logloss_1x2": round(ll_1x2 / n, 5),
        "brier_1x2": round(brier_1x2 / n, 5),
        "logloss_ou25": round(ll_ou25 / n, 5),
        "brier_ou25": round(brier_ou25 / n, 5),
        "pick_accuracy_1x2_pct": round(100.0 * hits_1x2 / n, 2),
        "pick_accuracy_ou25_pct": round(100.0 * hits_ou25 / n, 2),
        "goal_bias_per_match": round((pred_goals - actual_goals) / n, 3),
    }
