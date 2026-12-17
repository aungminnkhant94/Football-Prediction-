# European Football Probabilistic Forecasting & Market Calibration

[![CI](https://github.com/aungminnkhant94/Football-Prediction-/actions/workflows/ci.yml/badge.svg)](https://github.com/aungminnkhant94/Football-Prediction-/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch A100](https://img.shields.io/badge/GPU-NVIDIA%20A100%2080GB-76b900)
![Protocol](https://img.shields.io/badge/evaluation-Chronological%20Holdout-10b981)

> **Interactive Visual Report (Live):** View live charts at [aungminnkhant94.github.io/Football-Prediction-](https://aungminnkhant94.github.io/Football-Prediction-/) (source: [`docs/index.html`](docs/index.html)).

A chronological forecasting study combining **a Dixon-Coles goal model** with a **Symmetric Residual PyTorch Neural Network** trained on **12 seasons of European football (`62,775` matches; `490,268` verified starting-lineup records)** and evaluated against sharp closing market implied probabilities (`Pinnacle` & `Betfair Exchange`).

---

## Executive Summary

The historical test covered **2,457 matches** played from 15 August 2025 through 14 December 2026. The pre-lineup model correctly classified **52.30% of match outcomes** and **57.92% of totals at 2.5 goals**, up from 50.31% and 55.92% for the baseline. That adds 49 correct predictions for each task.

1. Removing the old hand-tuned adjustments increased the share of the **1X2 log-loss gap closed** from 29.0% to 39.8%. This measures progress toward the closing market's log loss. Classification accuracy is reported separately above.
2. The historical pre-lineup run excluded starting lineups. Its daily refits could use results from the previous day. A forecast made 48 hours before kickoff may have less information available. A separate experiment included starting lineups.
3. The 50/50 blend of a regularized Dixon-Coles model and a residual neural network closed **68.7%** of the 1X2 log-loss gap and **67.8%** for totals. The lineup experiment closed 72.4% and 75.2% respectively.
4. **Estimated associations with lineup changes (`490,268` Starters):** Quantified real lineup shocks directly from historical lineups (`Backup GK +4.36%`, `Missing Regular Defender +1.94% each`, `Star Attacking Firepower +11.36% / -7.56%`, `Experienced Opponent XI -6.77%`).

---

## System Architecture

```mermaid
flowchart LR
    D["12-Year Historical Corpus<br/>62,775 Matches · 490,268 Starters<br/>Daily ClubElo + ESPN Boxscores"] --> G["Feature contract<br/>daily Pre-Lineup vs T-1h Kickoff-Hour"]
    G --> B["Base Dixon-Coles Intensity<br/>(Walk-Forward Expected Goals)"]
    B --> M1["Compact Regularized GLM<br/>(Exact Dixon-Coles Analytical Grad)"]
    B --> M2["Symmetric Residual PyTorch Net<br/>(7 Seeds x 2 Archs · NVIDIA A100)"]
    M1 --> E["50/50 Log-Space Ensemble"]
    M2 --> E
    E --> S["Dixon-Coles Score Matrix<br/>1X2 · O/U 2.5 · BTTS Probabilities"]
    S --> V["Chronological test set<br/>2,457 Unseen Matches (2025-27)"]
```

---

## Historical test results (`2,457` Unseen Matches, `Aug 2025–Dec 2026`)

The training period ends in 2023, followed by validation through the 2024–25 season. The figures below come from the saved chronological test. The demo checks the arithmetic using summary files.

> **Reading `% Gap Closed`:** Measures how much of the log-loss gap from the **Baseline (`0%`)** to **Sharp Closing Market Probabilities (`100%`)** each stage closed — **higher is better**.

### Weight Class 1: Pre-Lineup (`daily` — Runtime-Asserted ZERO Lineup Features)

| Stage / Model | Goal NLL (↓) | 1X2 Log-Loss (↓) | 1X2 Gap Closed (↑) | O/U 2.5 Log-Loss (↓) | O/U 2.5 Gap Closed (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline Dixon-Coles + Hand Heuristics | 2.99170 | 1.01394 | Baseline (0.0%) | 0.69353 | Baseline (0.0%) |
| 2. Upgraded Base + Old Hand Heuristics | 2.95887 | 1.00262 | 29.0% | 0.68132 | 44.4% |
| 3. Upgraded Base (All Heuristics Removed) | 2.94987 | 0.99838 | 39.8% | 0.67961 | 50.6% |
| 4. Learned 3-Rule Dixon-Coles GLM | 2.94073 | 0.99042 | 60.2% | 0.67788 | 56.9% |
| 5. + Exact Daily Pre-Match ClubElo | 2.93863 | 0.98942 | 62.7% | 0.67719 | 59.4% |
| 6. Pre-Lineup Compact GLM (15 Features) | 2.93475 | 0.98771 | 67.1% | 0.67573 | 64.7% |
| 7. Pre-Lineup Symmetric Residual NN (A100) | 2.93500 | 0.98739 | 67.9% | 0.67495 | 67.5% |
| **8. Pre-Lineup Hybrid Champion (50/50)** | **2.93356** | **0.98709** | **68.7%** | **0.67488** | **67.8%** |

### Weight Class 2: Kickoff-Hour (`T-1h` — Official Starting-11 Included, vs. Closing Market)

| Stage / Model | Goal NLL (↓) | 1X2 Log-Loss (↓) | 1X2 Gap Closed (↑) | O/U 2.5 Log-Loss (↓) | O/U 2.5 Gap Closed (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 9. Kickoff-Hour Compact GLM (25 Features) | 2.93290 | 0.98607 | 71.3% | 0.67338 | 73.2% |
| 10. Kickoff-Hour Symmetric Residual NN (A100) | 2.93476 | 0.98618 | 71.0% | 0.67313 | 74.2% |
| **11. Kickoff-Hour Hybrid Champion (50/50)** | **2.93256** | **0.98566** | **72.4%** | **0.67283** | **75.2%** |
| *Sharp Closing Market Ceiling (Pinnacle / Betfair)* | *—* | *0.97486* | *100.0%* | *0.66602* | *100.0%* |

### Five-League test results (`2,457` Unseen Matches)

| League (`Matches`) | Pre-Lineup `daily` (1X2 / O/U 2.5) | Kickoff-Hour `T-1h` (1X2 / O/U 2.5) |
| :--- | :---: | :---: |
| **English Premier League** (`530`) | 64.5% / 83.7% | 76.6% / **92.7%** |
| **Italian Serie A** (`530`) | 73.4% / 78.5% | 67.3% / **100.7%** *(beat closing market)* |
| **French Ligue 1** (`432`) | **76.4%** / 67.6% | 71.0% / 72.5% |
| **German Bundesliga** (`423`) | 63.7% / 63.9% | 75.4% / 58.1% |
| **Spanish La Liga** (`542`) | 64.0% / 36.1% | 73.1% / 45.2% |

---

## Key Empirical Discoveries (`490,268` Starters, `14,507` Training Matches)

| Real Football Signal | Estimated Goal Impact | Statistical Strength |
| :--- | :---: | :---: |
| **Backup Goalkeeper Starts (Opponent)** | **+4.36%** opponent goals | `z = +2.25` |
| **Missing Regular Starting Defenders** | **+1.94%** per missing starter | `z = +2.84` |
| **Starting-11 Attack Firepower / Missing Star Share** | **+11.36%** / **-7.56%** | `z = +2.53` / `-1.72` |
| **Experienced Opponent Starting XI** | **-6.77%** goals conceded | `z = -2.25` |
| **Late-Season Match Openness** | **+5.65%** total goals | `z = +3.66` |
| **Rolling Ball Possession (+10% share)** | **+5.46%** scoring intensity | `z = +2.83` |
| **Sustained Blocked-Shot Pressure** | **+4.44%** scoring intensity | `z = +2.54` |

---

## Repository Layout

```text
├── README.md                          # Project overview & verified sealed-test results
├── docs/
│   ├── index.html                     # Interactive visual showcase (GitHub Pages ready)
│   └── METHODOLOGY.md                 # Full study protocol, splits, and design rationale
├── src/
│   ├── dixon_coles.py                 # Dixon-Coles score matrix, probabilities & Goal NLL
│   ├── features_contract.py           # Pre-lineup and kickoff input checks
│   ├── metrics.py                     # Proper scoring rules, geometric blend & gap-closed %
│   └── residual_goal_net.py           # Symmetric Residual PyTorch MLP/GatedNet architecture
├── evaluation/
│   └── run_demo_evaluation.py         # Reproducible CLI verification of math & JSON results
├── results/
│   ├── validation_2023_25.json        # External validation metrics (3,504 matches)
│   └── sealed_test_2025_27.json       # Historical test metrics (2,457 matches)
├── tests/
│   └── test_leakage_guards.py         # Automated pytest suite for math & anti-leakage guards
└── .github/workflows/ci.yml           # Automated GitHub Actions CI verification
```

---

## Quickstart (Verify Locally in 5 Seconds)

```bash
pip install numpy scipy pytest
pytest -v
python evaluation/run_demo_evaluation.py
```

For full study details, see [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) or open [`docs/index.html`](docs/index.html) in any browser.
