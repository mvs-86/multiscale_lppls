# Multi-Scale LPPLS Bubble Detection & Gold Return Forecasting

Python reproduction of **Gabauer, Gupta, Karmakar & Nielsen (2022) — "Stock Market Bubbles and the Forecastability of Gold Returns (and Volatility)"** ([Working Paper 2022-28](https://www.up.ac.za/media/shared/61/WP/wp_2022_28.zp226219.pdf), University of Pretoria).

## Overview

The pipeline has two stages:

1. **Bubble Detection** — Multi-Scale LPPLS Confidence Indicators (LPPLS-CI) for 12 stock markets (G7 + BRICS) at short, medium, and long time-scales.
2. **Forecasting** — LASSO-augmented AR(1) model using bubble indicators to forecast weekly gold returns and volatility (via TVPGARCH), evaluated with the Clark-West test.

## Methodology

### LPPLS Model (Filimonov & Sornette 2013)

The Log-Periodic Power Law Singularity model fits log price-dividend ratios:

```
E[ln p(t)] = A + B·(tc−t)^m + C1·(tc−t)^m·cos[ω·ln(tc−t)] + C2·(tc−t)^m·sin[ω·ln(tc−t)]
```

Linear parameters `{A, B, C1, C2}` are solved analytically via 4×4 normal equations. Nonlinear parameters `{tc, m, ω}` are estimated with SLSQP and multiple random restarts.

### Multi-Scale CI (Demirer et al. 2019; Sornette et al. 2015)

For each weekly endpoint, LPPLS is fitted over many overlapping windows at three scales:

| Scale | Window length (trading days) | Windows |
|-------|------------------------------|---------|
| Short | 30–90 | 30 |
| Medium | 90–300 | 105 |
| Long | 300–745 | 223 |

Qualified fits (passing m, ω, tc, oscillation O, and damping D filters) are counted separately for positive (B < 0) and negative (B > 0) bubbles. The CI is the fraction of qualified fits.

### LASSO Forecasting (Karmakar et al. 2021a)

```
y_t = a0 + a1·y_{t-1} + Σ β_j·x_{t,j} + e_t
```

- **42 predictors** (G7 dataset) or **72 predictors** (G7+BRICS): 6 CI series × country
- λ selected as `lambda.1se` equivalent (most-regularized within 1 SE of CV minimum)
- **Block-mean residual correction** adjusts h-step aggregated forecasts for systematic bias
- Evaluated against AR(1) benchmark using the **Clark-West (2007) test**

### TVPGARCH Volatility (Karmakar & Roy 2021)

Time-varying parameter GARCH(1,1) estimated via local MLE with the Epanechnikov kernel:

```
σ_t² = α0(t/n) + α1(t/n)·y²_{t-1} + β1(t/n)·σ²_{t-1}
```

## Installation

```bash
git clone https://github.com/mvs-86/multiscale_lppls.git
cd multiscale_lppls
pip install -r requirements.txt
```

**Dependencies**: `numpy`, `scipy`, `pandas`, `scikit-learn`, `statsmodels`, `matplotlib`, `joblib`, `yfinance`, `pandas-datareader`

## Usage

```bash
# Full pipeline (G7, 42 predictors)
python main.py --stage all --dataset g7

# Individual stages
python main.py --stage data          # fetch & cache data
python main.py --stage lppls         # compute LPPLS-CI (slow)
python main.py --stage tvpgarch      # estimate gold volatility
python main.py --stage forecast      # run LASSO + CW test
python main.py --stage plot          # generate figures

# G7 + BRICS (72 predictors, 1999–2020 sample)
python main.py --stage all --dataset g7_brics

# Control parallelism
python main.py --stage lppls --n_jobs 4
```

Intermediate results are saved to `data/output/` as parquet files; stages can be resumed independently.

## Data Sources

| Series | Source | Notes |
|--------|--------|-------|
| Gold prices | FRED (`GOLDAMGBD228NLBM`) | Daily LBMA gold (USD); weekly average |
| Stock P/D ratios | yfinance (index prices + dividends) | 12 countries; approximation of Refinitiv Datastream |

Data is cached to `data/cache/` after first fetch. For exact replication, provide proprietary Refinitiv and LBMA data as CSVs in `data/raw/`.

## Tests

```bash
pytest tests/ -v         # 46 tests
```

## Project Structure

```
multiscale_lppls/
├── lppls/
│   ├── model.py                  # LPPLS fitting (linear solve + SLSQP)
│   ├── filters.py                # Qualification filters + bubble sign
│   └── confidence_indicator.py   # Multi-scale CI (parallelized)
├── forecasting/
│   ├── lasso_forecast.py         # LASSO AR(1), block-mean correction, CW test
│   └── tvpgarch.py               # TVPGARCH local MLE
├── data/
│   ├── loader.py                 # Data fetching with parquet cache
│   └── preprocessing.py          # Weekly aggregation, log transforms, alignment
├── tests/                        # Unit and integration tests
├── main.py                       # Pipeline CLI
└── requirements.txt
```

## Reference

> Gabauer, D., Gupta, R., Karmakar, S., & Nielsen, J. (2022). Stock Market Bubbles and the Forecastability of Gold Returns (and Volatility). *Department of Economics Working Paper 2022-28*, University of Pretoria.

## License

MIT
