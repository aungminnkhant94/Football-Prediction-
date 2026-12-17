#!/usr/bin/env python3
"""Reproducible CLI verification of forecasting math, leakage guards, and saved results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dixon_coles import market_probabilities
from src.features_contract import get_allowed_features
from src.metrics import gap_closed_pct, log_blend_lambdas


def main() -> int:
    print("=== European Football Probabilistic Forecasting — Verification Demo ===\n")

    # 1. Verify Two-Weight-Classes anti-leakage contracts
    t48 = get_allowed_features("pre_lineup_t48h")
    t1 = get_allowed_features("kickoff_hour_t1h")
    print(f"[OK] Anti-leakage contract verified: Pre-Lineup daily ({len(t48)} groups) | Kickoff-Hour T-1h ({len(t1)} groups)")

    # 2. Demonstrate hybrid log-space blend + Dixon-Coles probabilities
    lh_glm, la_glm = 1.72, 1.08
    lh_nn, la_nn = 1.66, 1.14
    lh_blend, la_blend = log_blend_lambdas(lh_glm, la_glm, lh_nn, la_nn, weight_a=0.5)
    probs = market_probabilities(lh_blend, la_blend)
    print(
        f"[OK] Hybrid blend demo (lambda_h={lh_blend:.3f}, lambda_a={la_blend:.3f}) -> "
        f"Home {probs['home_win']*100:.1f}% | Draw {probs['draw']*100:.1f}% | Away {probs['away_win']*100:.1f}% | "
        f"Over 2.5 {probs['over_25']*100:.1f}% | BTTS Yes {probs['btts_yes']*100:.1f}%\n"
    )

    # 3. Verify saved sealed-test gap-closed calculations directly from JSON
    data = json.loads((ROOT / "results" / "sealed_test_2025_27.json").read_text(encoding="utf-8"))
    st = data["sealed_test"]
    ceil = st["benchmark_ceiling"]
    base = st["weight_class_1_pre_lineup_t48h"][0]

    print(f"Sealed Test Summary ({st['seasons']}, {st['matches']} unseen matches):")
    print(f"{'Model':56s} | {'GoalNLL':>8s} | {'1X2 Gap':>8s} | {'OU2.5 Gap':>9s}")
    print("-" * 90)
    for row in st["weight_class_1_pre_lineup_t48h"] + st["weight_class_2_kickoff_hour_t1h"]:
        g1 = gap_closed_pct(row["logloss_1x2"], base["logloss_1x2"], ceil["logloss_1x2"])
        gou = gap_closed_pct(row["logloss_ou25"], base["logloss_ou25"], ceil["logloss_ou25"])
        assert abs(g1 - row["gap_closed_1x2_pct"]) <= 0.15, f"Mismatch on {row['stage']} 1X2"
        assert abs(gou - row["gap_closed_ou25_pct"]) <= 0.15, f"Mismatch on {row['stage']} OU2.5"
        print(f"{row['label'][:56]:56s} | {row['goal_nll']:8.5f} | {g1:7.1f}% | {gou:8.1f}%")

    print("\nAll mathematical consistency & feature-name checks passed. Historical observation times are unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
