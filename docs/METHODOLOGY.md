# Methodology & Anti-Leakage Study Design

This document details the data construction, chronological evaluation protocol, model architecture, and ablation discipline behind the European Football Probabilistic Forecasting framework.

---

## 1. Dataset Construction (`2014–2026`)

All matches were compiled strictly chronologically with 100% club-name alignment (`171 / 171` Top-5 clubs across `65` league-seasons, zero split aliases):

| Component | Seasons | Matches | Role |
| :--- | :---: | :---: | :--- |
| **Big-5 Core Leagues** *(EPL, LaLiga, SerieA, Bundesliga, Ligue 1)* | 2014–2027 | `22,294` | Primary modeling & evaluation corpus |
| **Second-Division Feeder Leagues** | 2014–2026 | `25,890` | Promotion/relegation strength calibration |
| **UEFA & Domestic Cup Matches** | 2014–2026 | `14,591` | Midweek congestion, travel & extra-time context |
| **ESPN Big-5 Boxscores & Lineups** | 2014–2026 | `22,286` (`99.96%`) | Match-control stats + `490,268` verified player starts (`22.00/match`) |
| **Daily Pre-Match ClubElo Ratings** | 2014–2026 | `100%` coverage | Strict `< match_date` cross-league strength prior |

---

## 2. Strict Chronological Split (Zero Shuffling)

Random k-fold cross-validation leaks future team form, transfers, and league scoring drifts into historical matches. Every experiment enforces a strict forward-in-time split:

1. **Warm-Up (`2014–15`, `1,826` matches):** Initializes walk-forward Dixon-Coles team attack/defense intensities.
2. **Training Pool (`2015–23`, `14,507` matches):**
   - `Inner_Train` (`2015–21`, `10,855` matches) fits candidate models.
   - `Inner_Val` (`2021–23`, `3,652` matches) selects L2 regularization penalties, neural-network early-stopping epochs, and ensemble weights.
3. **External Validation (`2023–25`, `3,504` matches):** Checks generalization on two full unseen modern seasons before unlocking the test vault.
4. **Chronological test set (`2025–27`, `2,457` matches):** Retrained on `2015–25` (`18,011` matches) using **100% frozen hyperparameters** from `Inner_Val`, then evaluated on fixtures through 14 December 2026.

---

## 3. Two-Weight-Classes Evaluation Rule

The feature contract checks column names for lineup and market information. The original daily evaluation fits the model using earlier calendar days. For example, a Saturday prediction could include Friday's result. A fixed 48-hour cutoff requires individual observation timestamps. The original forecast archive lacks those timestamps. Its results describe historical performance with daily updates.

The identifier `pre_lineup_t48h` is retained for compatibility with existing code and results. Treat it as the name of the pre-lineup feature set. The two input sets are as follows.

- **Weight Class 1 — Pre-Lineup (`daily`):** Only prior scores, prior-day ClubElo ratings, rolling completed-match control stats (possession, pass accuracy, blocked shots, shot-based expected goals), and public fixture calendars. Any Starting-11 (`xi_*`) or market-odds (`odds_*`, `mkt_*`) feature triggers an immediate `ValueError`.
- **Weight Class 2 — Kickoff-Hour (`T-1h`):** Adds official Starting-11 features (attacking firepower, missing star share, missing regular defenders, backup goalkeeper indicator, lineup continuity, and experience) and is benchmarked **exclusively** against sharp closing market probabilities (which also incorporate official lineups).

---

## 4. Hybrid Model Architecture

### Base Intensity
Daily walk-forward Dixon-Coles expected goals (`lambda_home`, `lambda_away`) establish a physically grounded Poisson baseline with low-score correlation `rho = -0.13` and bounds `[0.30, 5.00]`.

### Component A — Compact Regularized Dixon-Coles GLM
Learns log-space multiplicative corrections via L-BFGS-B using exact analytical Dixon-Coles gradients and Fisher standard errors. Key empirical finding: **8 of 10 legacy hand-tuned domain rules** collapsed to zero or negative effect size when estimated jointly, leaving clean shrinkage calibration, ClubElo strength, late-season openness, rolling match-control stats, and (in `T-1h`) statistically significant lineup shocks.

### Component B — Symmetric Residual PyTorch Neural Network (`NVIDIA A100-SXM4-80GB`)
Implemented in `src/residual_goal_net.py`:
- **Team Symmetry:** A single shared network predicts the home correction from vector `z_home` and the away correction from the mirrored vector `z_away`, sharing parameters across both team perspectives.
- **Zero-Initialized Residual Head:** Every random seed starts identically at the Dixon-Coles baseline (`delta = 0`), learning only non-linear interaction residuals (e.g., midweek European schedule × team style / rotation).
- **Multi-Seed Dual-Architecture Ensemble:** Averages `7` random seeds across two complementary topologies (`GatedNet (64, 32)` with linear skip + `Compact MLP (32,)`), trained directly on differentiable Dixon-Coles Goal NLL.

### Log-Space Ensemble (`50% GLM + 50% Residual NN`)
Combining the disciplined GLM with the interaction-aware neural network in log-goal space outperformed every individual component on both External Validation (`2.90723` T-1h; `2.91285` daily) and the historical test set (`2.93256` T-1h; `2.93356` daily).

---

## 5. Proper Scoring Rules & Calibration Ceiling

All models are evaluated using strictly proper scoring rules:
- **Joint Goal NLL:** Exact Dixon-Coles negative log-likelihood over realized scorelines `(home_goals, away_goals)`.
- **1X2 Multi-Class Log-Loss & Brier Score** and **O/U 2.5 Binary Log-Loss & Brier Score**.
- **Relative Gap Closed (`%`):**
  $$\text{Gap Closed (\%)} = 100 \times \frac{\text{Loss}_{\text{Baseline}} - \text{Loss}_{\text{Model}}}{\text{Loss}_{\text{Baseline}} - \text{Loss}_{\text{Market}}}$$
  Normalizes improvement cleanly between the legacy baseline (`0%`) and sharp closing market probabilities (`100%`).
