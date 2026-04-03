# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal

Reproduce the methodology from **Gabauer, Gupta, Karmakar & Nielsen (2022) — "Stock Market Bubbles and the Forecastability of Gold Returns (and Volatility)"** in Python. The paper has two main stages:

1. **Bubble Detection**: Multi-Scale LPPLS Confidence Indicator (LPPLS-CI) for 12 stock markets (G7 + BRICS), applied to weekly log price-dividend ratios.
2. **Forecasting**: Use bubble indicators as predictors in a LASSO-augmented AR(1) model to forecast weekly gold returns and volatility (via TVPGARCH).

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (G7 only)
python main.py --stage all --dataset g7

# Run a specific stage
python main.py --stage data
python main.py --stage lppls --dataset g7
python main.py --stage tvpgarch
python main.py --stage forecast --dataset g7
python main.py --stage plot

# Run with G7 + BRICS (72 predictors, shorter sample: 1999–2020)
python main.py --stage all --dataset g7_brics

# Control parallelism (default: all cores)
python main.py --stage lppls --n_jobs 4

# Run tests
pytest tests/ -v
pytest tests/test_lppls_model.py -v  # single test file
```

## Architecture

```
multiscale_lppls/
├── lppls/
│   ├── model.py               # Core LPPLS fit: linear params (4×4 matrix eq.) + SLSQP for nonlinear
│   ├── filters.py             # Filter conditions (m, ω, tc, O, D thresholds) + bubble classification
│   └── confidence_indicator.py  # Multi-scale CI: sliding windows → fraction of qualified fits (parallelized)
├── forecasting/
│   ├── lasso_forecast.py      # LASSO AR(1) + block-mean residual correction + Clark-West test
│   └── tvpgarch.py            # TVPGARCH(1,1) with Epanechnikov kernel local MLE
├── data/
│   ├── loader.py              # Fetch gold (FRED) and stock P/D ratios (yfinance) with parquet caching
│   └── preprocessing.py       # Weekly aggregation, log-returns, alignment with lag
├── tests/                     # 46 unit + integration tests
├── main.py                    # CLI pipeline orchestrator
└── requirements.txt
```

## Key Equations (from the paper)

### LPPLS Model (Filimonov-Sornette 2013 reparametrization)

```
E[ln p(t)] = A + B·f + C1·g + C2·h
  where:
    f = (tc - t)^m
    g = (tc - t)^m · cos[ω · ln(tc - t)]
    h = (tc - t)^m · sin[ω · ln(tc - t)]
```

**Nonlinear params**: {tc, m, ω} — estimated via SLSQP with multiple random restarts  
**Linear params**: {A, B, C1, C2} — solved analytically via 4×4 normal equations (eq. 6 in paper)

### Filter Conditions

After fitting, a fit is "qualified" only if ALL hold:
- `m ∈ [0.01, 0.99]`
- `ω ∈ [2, 15]`
- `tc ∈ [max(t2-60, t2-0.5·(t2-t1)), min(t2+252, t2+0.5·(t2-t1))]`
- `O = (ω / 2π) · ln((tc - t1) / (tc - t2)) > 2.5`
- `D = m·|B| / (ω·|C|) > 0.5`  where `|C| = sqrt(C1² + C2²)`

**Positive bubble** (crash expected): qualified fit has `B < 0`  
**Negative bubble** (rally expected): qualified fit has `B > 0`

### Multi-Scale Confidence Indicator

For each endpoint t2 (stepped at 5 trading days), sweep t1 over a window range (step 2 trading days):
- **Short-term**: `dt ∈ [30, 90]` → 30 windows
- **Medium-term**: `dt ∈ [90, 300]` → 105 windows
- **Long-term**: `dt ∈ [300, 745]` → 223 windows

CI = fraction of qualified fits (positive or negative separately) at each t2.

### LASSO Forecasting (Model 2 vs AR(1) benchmark)

```
Model 1 (benchmark): y_t = a0 + a1·y_{t-1} + e_t
Model 2 (LASSO):     y_t = a0 + a1·y_{t-1} + Σ_j β_j·x_{t,j} + e_t
```

Predictors `x_{t,j}`: 42 bubble indicators for G7 or 72 for G7+BRICS.  
λ selection: most-regularized within 1 SE of minimum CV error (equivalent to `lambda.1se` in R's `cv.glmnet`).

**Block-mean residual correction** (Karmakar et al. 2021a):
1. Fit LASSO → get in-sample residuals `ê_t = y_t - ŷ_t`
2. Form non-overlapping block means of size h: `ê_{i,h} = mean(ê_{(i-1)h+1}, ..., ê_{i·h})`
3. Final h-step forecast: `mean(ŷ_{T+1}, ..., ŷ_{T+h}) + mean(ê_h)`

Evaluation: **Clark-West (CW) test** p-values (one-sided). p < 0.10 → Model 2 outperforms AR(1).

### TVPGARCH Volatility

```
σ_t² = α0(t/n) + α1(t/n)·y²_{t-1} + β1(t/n)·σ²_{t-1}
```

Parameters estimated via local MLE with Epanechnikov kernel `K(u) = 0.75(1−u²)·1(|u|≤1)`.  
Bandwidth `bn` selected by cross-validation on log-likelihood.

## Data

- **Gold prices**: Fetched from FRED (`GOLDAMGBD228NLBM`). Weekly average from daily. Jan 1973 – Sep 2020.
- **Stock price-dividend ratios**: Approximated via yfinance index prices + dividend history. 12 countries (G7 + BRICS).
- Data is cached to `data/cache/` as parquet files after first fetch.
- For exact replication: place LBMA and Refinitiv Datastream CSVs under `data/raw/` and update `data/loader.py`.

## Implementation Notes

- LPPLS CI computation is highly parallelized via `joblib` (outer loop over t2 endpoints).
- Long-term scale requires up to 745-day windows; the full G7 pipeline runs thousands of SLSQP fits.
- TVPGARCH estimation uses a coarser grid (`n_grid`) then interpolates to full resolution for efficiency.
- The free-API data approximates but does not exactly match the Refinitiv/LBMA proprietary data used in the paper.
