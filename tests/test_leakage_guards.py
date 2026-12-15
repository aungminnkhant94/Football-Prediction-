"""Unit tests for Dixon-Coles probability math, scoring rules, and anti-leakage contracts.

Compatible with both `pytest -v` (GitHub Actions CI) and stdlib `python -m unittest`.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from src.dixon_coles import goal_nll, market_probabilities, score_matrix
from src.features_contract import assert_no_leakage, get_allowed_features
from src.metrics import evaluate_predictions, gap_closed_pct, log_blend_lambdas

ROOT = Path(__file__).resolve().parents[1]


class TestForecastingAndLeakageGuards(unittest.TestCase):
    def test_score_matrix_is_valid_distribution(self) -> None:
        mat = score_matrix(1.65, 1.12)
        self.assertEqual(mat.shape, (11, 11))
        self.assertTrue(math.isclose(float(mat.sum()), 1.0, rel_tol=1e-9, abs_tol=1e-9))
        self.assertGreaterEqual(float(mat.min()), 0.0)

    def test_market_probabilities_sum_to_one(self) -> None:
        probs = market_probabilities(1.80, 0.95)
        self.assertTrue(math.isclose(probs["home_win"] + probs["draw"] + probs["away_win"], 1.0, abs_tol=1e-9))
        self.assertTrue(math.isclose(probs["over_25"] + probs["under_25"], 1.0, abs_tol=1e-9))
        self.assertTrue(math.isclose(probs["btts_yes"] + probs["btts_no"], 1.0, abs_tol=1e-9))
        self.assertGreater(probs["home_win"], probs["away_win"])

    def test_pre_lineup_contract_blocks_starting_xi_and_odds(self) -> None:
        allowed = get_allowed_features("pre_lineup_t48h")
        self.assertGreater(len(allowed), 15)
        assert_no_leakage(allowed, "pre_lineup_t48h")

        with self.assertRaisesRegex(ValueError, "lineup leakage"):
            assert_no_leakage(["clubelo_diff", "xi_backup_goalkeeper_flag"], "pre_lineup_t48h")

        with self.assertRaisesRegex(ValueError, "Market-odds leakage"):
            assert_no_leakage(["clubelo_diff", "odds_home_closing"], "pre_lineup_t48h")

    def test_kickoff_hour_contract_allows_lineups_but_blocks_odds(self) -> None:
        allowed = get_allowed_features("kickoff_hour_t1h")
        self.assertIn("xi_backup_goalkeeper_flag", allowed)
        assert_no_leakage(allowed, "kickoff_hour_t1h")

        with self.assertRaisesRegex(ValueError, "Market-odds leakage"):
            assert_no_leakage(["xi_backup_goalkeeper_flag", "pinnacle_implied_home"], "kickoff_hour_t1h")

    def test_metrics_and_geometric_blend(self) -> None:
        lh, la = log_blend_lambdas(1.0, 2.0, 4.0, 0.5, weight_a=0.5)
        self.assertTrue(math.isclose(lh, 2.0, rel_tol=1e-9))
        self.assertTrue(math.isclose(la, 1.0, rel_tol=1e-9))

        self.assertEqual(gap_closed_pct(1.00, 1.00, 0.90), 0.0)
        self.assertEqual(gap_closed_pct(0.95, 1.00, 0.90), 50.0)
        self.assertEqual(gap_closed_pct(0.90, 1.00, 0.90), 100.0)

        summary = evaluate_predictions([
            {"home_goals": 2, "away_goals": 1, "lambda_home": 1.8, "lambda_away": 1.0},
            {"home_goals": 0, "away_goals": 0, "lambda_home": 1.1, "lambda_away": 1.0},
        ])
        self.assertEqual(summary["matches"], 2)
        self.assertGreater(summary["goal_nll"], 0.0)
        self.assertGreater(goal_nll(1, 0, 1.6, 1.0), 0.0)

    def test_saved_sealed_test_json_consistency(self) -> None:
        payload = json.loads((ROOT / "results" / "sealed_test_2025_27.json").read_text(encoding="utf-8"))
        st = payload["sealed_test"]
        ceil = st["benchmark_ceiling"]
        base = st["weight_class_1_pre_lineup_t48h"][0]

        for row in st["weight_class_1_pre_lineup_t48h"] + st["weight_class_2_kickoff_hour_t1h"]:
            calc_1x2 = gap_closed_pct(row["logloss_1x2"], base["logloss_1x2"], ceil["logloss_1x2"])
            calc_ou = gap_closed_pct(row["logloss_ou25"], base["logloss_ou25"], ceil["logloss_ou25"])
            self.assertLessEqual(abs(calc_1x2 - row["gap_closed_1x2_pct"]), 0.15)
            self.assertLessEqual(abs(calc_ou - row["gap_closed_ou25_pct"]), 0.15)


if __name__ == "__main__":
    unittest.main()
