"""Strict Two-Weight-Classes feature contract with runtime anti-leakage guards.

Checks feature names only. The legacy pre_lineup_t48h label does not verify
observation times. Feature sets:
  - Weight Class 1 (Pre-Lineup, daily): Strictly prior match scores, daily pre-match
    ClubElo ratings, rolling past match-control statistics, and public fixture calendars.
    Starting-11 lineup columns and external market-odds columns are forbidden.
  - Weight Class 2 (Kickoff-Hour, T-1h): Adds official Starting-11 squad & lineup
    features once released ~60 minutes before kickoff. External market-odds remain forbidden.
"""

from __future__ import annotations

from typing import Iterable, Tuple

PRE_LINEUP_FEATURES: Tuple[str, ...] = (
    # Base statistical intensity & sample maturity
    "base_log_lambda_home",
    "base_log_lambda_away",
    "base_matches_home",
    "base_matches_away",
    # Strictly prior-day cross-league ClubElo power ratings
    "clubelo_home_rel",
    "clubelo_away_rel",
    "clubelo_diff",
    "clubelo_momentum_home",
    "clubelo_momentum_away",
    # Rolling match-control statistics from strictly completed prior matches
    "rolling_rxg_for_25",
    "rolling_rxg_against_25",
    "rolling_rxg_for_10",
    "rolling_rxg_against_10",
    "rolling_finishing_residual_10",
    "rolling_possession_10",
    "rolling_pass_accuracy_10",
    "rolling_blocked_shots_for_10",
    "rolling_blocked_shots_against_10",
    # Public fixture congestion, rest, and calendar context
    "season_progress",
    "late_season_flag",
    "derby_flag",
    "midweek_uefa_played",
    "midweek_uefa_away",
    "midweek_uefa_extra_time",
    "midweek_domestic_cup",
    "rest_days_scaled",
    "next_match_uefa_flag",
    "league_one_hot",
)

KICKOFF_HOUR_EXTRA_FEATURES: Tuple[str, ...] = (
    # Official Starting-11 features (available ~60 minutes pre-kickoff ONLY)
    "xi_attack_power",
    "xi_attack_delta_vs_typical",
    "xi_missing_attack_share",
    "xi_missing_regular_defenders",
    "xi_backup_goalkeeper_flag",
    "xi_goalkeeper_skill",
    "xi_xgchain_sum",
    "xi_lineup_continuity",
    "xi_avg_prior_starts",
)

FORBIDDEN_MARKET_PREFIXES: Tuple[str, ...] = ("odds_", "mkt_", "closing_", "pinnacle_", "betfair_")
LINEUP_TOKENS: Tuple[str, ...] = ("xi_", "_xi_", "lineup_", "starter_")


def assert_no_leakage(feature_names: Iterable[str], weight_class: str) -> None:
    """Fail fast if any feature violates the requested Weight Class boundary."""
    if weight_class not in ("pre_lineup_t48h", "kickoff_hour_t1h"):
        raise ValueError(f"Unknown weight_class: {weight_class}")

    for name in feature_names:
        low = name.lower()
        if any(low.startswith(pref) for pref in FORBIDDEN_MARKET_PREFIXES):
            raise ValueError(f"Market-odds leakage detected in feature '{name}'")
        if weight_class == "pre_lineup_t48h":
            if any(tok in low for tok in LINEUP_TOKENS):
                raise ValueError(
                    f"Starting-11 lineup leakage detected in Pre-Lineup (daily) feature '{name}'"
                )


def get_allowed_features(weight_class: str) -> Tuple[str, ...]:
    """Return verified feature tuple for the chosen Weight Class."""
    if weight_class == "pre_lineup_t48h":
        feats = PRE_LINEUP_FEATURES
    elif weight_class == "kickoff_hour_t1h":
        feats = PRE_LINEUP_FEATURES + KICKOFF_HOUR_EXTRA_FEATURES
    else:
        raise ValueError(f"Unknown weight_class: {weight_class}")
    assert_no_leakage(feats, weight_class)
    return feats
