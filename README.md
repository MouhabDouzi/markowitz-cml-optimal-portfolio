# 📈 From Utility to Optimal Portfolio: The Markowitz–CML Framework

> *A research-grounded, fully reproducible Python notebook covering the complete derivation from investor utility to closed-form optimal asset allocation — calibrated on S&P 500 parameters.*

---

## Overview

This repository implements the full **Markowitz (1952) → Tobin (1958) → Optimal Allocation** pipeline:

```
U = E[Rp] − ½Aσp²          (Investor utility)
         ↓
E[Rp] = Rf + y·ERP          (Capital Market Line)
σp = y·σm
         ↓
y* = ERP / (A·σm²)          (Optimal risky allocation — CLOSED FORM)
σp* = y*·σm
```

## Mathematical Derivation

| Step | Equation | Description |
|------|----------|-------------|
| 1 | `U = E[Rp] − ½Aσp²` | Mean-variance utility (Markowitz 1952) |
| 2 | `E[Rp] = Rf + y·(E[Rm]−Rf)` | CML return (Tobin 1958) |
| 3 | `σp = y·σm` | CML risk |
| 4 | `U(y) = Rf + y·ERP − ½A·y²·σm²` | Substituted utility |
| 5 | `dU/dy = 0` | First-order condition |
| **6** | **`y* = ERP / (A·σm²)`** | **Optimal allocation ← key result** |
| 7 | `σp* = y*·σm` | Optimal portfolio risk |

## Outputs

| Figure | Content |
|--------|---------|
| `01_efficient_frontier_cml.png` | 50k Monte Carlo portfolios + QP efficient frontier + CML |
| `02_optimal_allocation_cml.png` | CML + indifference curves + optimal points for A=1..10 |
| `03_sensitivity_welfare.png` | ERP/σm sensitivity heatmap + welfare cost of suboptimal y |
| `04_rolling_optimal_allocation.png` | Time-varying y*(t) over 6 simulated years |
| `05_performance_comparison.png` | Out-of-sample backtest vs 1/N, Min-Var, Risk Parity |
| `06_summary.png` | Full derivation + numerical results summary |

## Calibrated Parameters (S&P 500, 2019–2024)

| Parameter | Value | Source |
|-----------|-------|--------|
| E[Rm] | 13.80% | Damodaran (2024 annual update) |
| σm | 18.20% | Ibbotson SBBI Yearbook 2024 |
| Rf | 5.25% | FRED DTB3 (2023–2024 avg) |
| ERP | 8.55% | Derived |

## Optimal Allocation Results

| Risk Aversion A | y* | E[Rp*] | σp* | Profile |
|----------------|-----|--------|-----|---------|
| 1 | 258% | 27.3% | 47.0% | Aggressive (leveraged) |
| 3 | 86% | 12.6% | 15.7% | Moderate |
| 5 | 52% | 9.7% | 9.4% | Cautious |
| 10 | 26% | 7.5% | 4.7% | Defensive |

## Literature Foundation

1. **Markowitz, H. (1952).** Portfolio Selection. *Journal of Finance*, 7(1), 77–91.
2. **Tobin, J. (1958).** Liquidity preference as behavior towards risk. *Review of Economic Studies*, 25(2), 65–86.
3. **Sharpe, W.F. (1964).** Capital asset prices. *Journal of Finance*, 19(3), 425–442.
4. **Merton, R.C. (1972).** An analytic derivation of the efficient portfolio frontier. *Journal of Financial & Quantitative Analysis*, 7(4), 1851–1872.
5. **Ledoit, O., & Wolf, M. (2004).** A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Empirical Finance*, 12(5), 603–621.
6. **DeMiguel, V., Garlappi, L., & Uppal, R. (2009).** Optimal versus naive diversification. *Review of Financial Studies*, 22(5), 1915–1953.
7. **López de Prado, M. (2016).** Building diversified portfolios that outperform out-of-sample. *Journal of Portfolio Management*, 42(4), 59–69.
8. **Zhang, Z., Zohren, S., & Roberts, S. (2020).** Deep reinforcement learning for trading. *Journal of Financial Data Science*, 2(2), 25–40.
9. **Campbell, J., & Viceira, L. (2002).** *Strategic Asset Allocation*. Oxford University Press.
10. **Cochrane, J. (2011).** Presidential Address: Discount rates. *Journal of Finance*, 66(4), 1047–1108.
11. **Damodaran, A. (2024).** Equity Risk Premiums (ERP): Determinants, Estimation and Implications. Stern NYU working paper.

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/markowitz-cml-optimal.git
cd markowitz-cml-optimal

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run (VS Code: open file → Run All Cells)
python markowitz_cml_optimal.py

# 4. Outputs appear in ./outputs/
```

### VS Code Jupyter Mode
Open `markowitz_cml_optimal.py` in VS Code with the **Jupyter extension** installed.
The `# %%` markers make each section an interactive cell. Click **Run Cell** on any section.

## Structure

```
markowitz-cml-optimal/
├── markowitz_cml_optimal.py   ← Main notebook (VS Code Jupyter cells)
├── requirements.txt
├── README.md
└── outputs/
    ├── 01_efficient_frontier_cml.png
    ├── 02_optimal_allocation_cml.png
    ├── 03_sensitivity_welfare.png
    ├── 04_rolling_optimal_allocation.png
    ├── 05_performance_comparison.png
    └── 06_summary.png
```
Author

Mouhab Douzi
B.Sc. Computer Science · MEDTECH – South Mediterranean University (SMU), Tunis
Interests: Artificial Intelligence · Data Science · FinTech · Quantitative Finance · Applied Mathematics

---

*⭐ If this notebook was useful, please star the repository and share on LinkedIn.*
