# European Football Probabilistic Forecasting & Market Calibration

[![CI](https://github.com/aungminnkhant94/Football-Prediction-/actions/workflows/ci.yml/badge.svg)](https://github.com/aungminnkhant94/Football-Prediction-/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch A100](https://img.shields.io/badge/GPU-NVIDIA%20A100%2080GB-76b900)
![Protocol](https://img.shields.io/badge/evaluation-Zero--Leakage%20Sealed%20Test-10b981)

> **Interactive Visual Report (Live):** View live charts at [aungminnkhant94.github.io/Football-Prediction-](https://aungminnkhant94.github.io/Football-Prediction-/) (source: [`docs/index.html`](docs/index.html)).

A leak-free quantitative modeling study combining **Dixon-Coles bivariate Poisson physics** with a **Symmetric Residual PyTorch Neural Network** trained on **12 seasons of European football (`62,775` matches; `490,268` verified starting-lineup records)** and evaluated against sharp closing market implied probabilities (`Pinnacle` & `Betfair Exchange`).

---

## Executive Summary

Most sports forecasting baselines either rely on unvalidated hand-tuned rules or accidentally leak future information (such as shuffling seasons or evaluating pre-kickoff lineup features against earlier market prices). This research framework solves both:

1. **Empirical Heuristic Audit:** Out-of-sample testing across `14,507` training matches and `3,504` validation matches proved that **8 of 10 conventional hand-crafted domain rules degraded calibration**; removing them alone immediately improved unseen accuracy (`29.0%` → `39.8%` on 1X2).
2. **Two-Weight-Classes Anti-Leakage Discipline:** Enforces a strict runtime contract separating **Pre-Lineup (`T-48h`, zero Starting-11 features)** from **Kickoff-Hour (`T-1h`, with official Starting-11)** so lineup timing never contaminates benchmarks.
3. **Hybrid Physics + A100 GPU Deep Learning:** Blending a regularized Dixon-Coles GLM (`50%`) with a 7-seed Symmetric Residual Neural Network (`50%`) trained on an **NVIDIA A100-SXM4-80GB** closed:
   - **Pre-Lineup (`T-48h`, ZERO lineups):** **`68.7%`** of the 1X2 gap and **`67.8%`** of the Over/Under 2.5 gap to sharp closing market probabilities across **`2,457` sealed unseen matches (`2025–2027`)**, adding **`+49` correct 1X2 calls** and **`+49` correct O/U 2.5 calls** over the baseline.
   - **Kickoff-Hour (`T-1h`, WITH Starting-11):** **`72.4%`** (1X2) and **`75.2%`** (O/U 2.5) of the gap closed — surpassing sharp closing market calibration on **Italian Serie A Over/Under 2.5 (`100.7%`)** and closing **`92.7%`** on **English Premier League O/U 2.5**.
4. **Measured Player-Absence Effects (`490,268` Starters):** Quantified real lineup shocks directly from historical lineups (`Backup GK +4.36%`, `Missing Regular Defender +1.94% each`, `Star Attacking Firepower +11.36% / -7.56%`, `Experienced Opponent XI -6.77%`).

---

## System Architecture

```mermaid
flowchart LR
    D["12-Year Historical Corpus<br/>62,775 Matches · 490,268 Starters<br/>Daily ClubElo + ESPN Boxscores"] --> G["Zero-Leakage Contract<br/>T-48h Pre-Lineup vs T-1h Kickoff-Hour"]
    G --> B["Base Dixon-Coles Intensity<br/>(Walk-Forward Expected Goals)"]
    B --> M1["Compact Regularized GLM<br/>(Exact Dixon-Coles Analytical Grad)"]
    B --> M2["Symmetric Residual PyTorch Net<br/>(7 Seeds x 2 Archs · NVIDIA A100)"]
    M1 --> E["50/50 Log-Space Ensemble"]
    M2 --> E
    E --> S["Dixon-Coles Score Matrix<br/>1X2 · O/U 2.5 · BTTS Probabilities"]
    S --> V["One-Shot Sealed Test Vault<br/>2,457 Unseen Matches (2025-27)"]
```

---

## Sealed Blind Test Results (`2,457` Unseen Matches, `2025–2027`)

*Hyperparameters, early-stopping epochs, and regularization penalties were locked strictly inside `2015–2023` (`Inner_Val: 2021–2023`), externally checked on `2023–2025` (`3,504` matches), and evaluated **once** on the sealed `2025–2027` test vault with zero test tuning.*

> **Reading `% Gap Closed`:** Measures how much of the calibration gap from the **Baseline (`0%`)** to **Sharp Closing Market Probabilities (`100%`)** each stage closed — **higher is better**.

### Weight Class 1: Pre-Lineup (`T-48h` — Runtime-Asserted ZERO Lineup Features)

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

### Five-League Sealed Test Breakdown (`2,457` Unseen Matches)

| League (`Matches`) | Pre-Lineup `T-48h` (1X2 / O/U 2.5) | Kickoff-Hour `T-1h` (1X2 / O/U 2.5) |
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
│   ├── features_contract.py           # Strict T-48h vs T-1h anti-leakage contract
│   ├── metrics.py                     # Proper scoring rules, geometric blend & gap-closed %
│   └── residual_goal_net.py           # Symmetric Residual PyTorch MLP/GatedNet architecture
├── evaluation/
│   └── run_demo_evaluation.py         # Reproducible CLI verification of math & JSON results
├── results/
│   ├── validation_2023_25.json        # External validation metrics (3,504 matches)
│   └── sealed_test_2025_27.json       # One-shot sealed blind test metrics (2,457 matches)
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
