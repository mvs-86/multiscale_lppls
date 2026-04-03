# Data Specification

Source: Gabauer et al. (2022), Section 3.1

---

## 1. Gold Price Data

| Attribute     | Value |
|---------------|-------|
| Source        | London Bullion Market Association (LBMA) |
| Frequency     | Daily → converted to weekly by averaging over trading days |
| Currency      | USD |
| G7 sample     | 1st week of January 1973 – 2nd week of September 2020 (~2489 weekly obs.) |
| BRICS sample  | 2nd week of February 1999 – 2nd week of September 2020 (~1120 weekly obs.) |

### Gold Returns

```
y_t = ln(gold_t / gold_{t-1})
```

where `gold_t` is the weekly average gold price. Gold returns are **positively skewed with excess kurtosis** (Jarque-Bera p-value ≈ 0.00, statistic ≈ 4878.11).

### Gold Volatility

Derived from the TVPGARCH model fitted to the gold return series. See `tvpgarch.md`.

---

## 2. Stock Market Data (for LPPLS bubble indicators)

| Attribute     | Value |
|---------------|-------|
| Source        | Refinitiv Datastream |
| Series        | Daily dividend-price ratio of stock price indices |
| Currency      | Local currencies |
| Transformation| Natural log of the dividend-price ratio: `ln(D_t / P_t)` |

### Countries and Sample Periods

| Group | Country      | Start date       |
|-------|-------------|------------------|
| G7    | Canada      | January 1973     |
| G7    | France      | January 1973     |
| G7    | Germany     | January 1973     |
| G7    | Italy       | January 1973     |
| G7    | Japan       | January 1973     |
| G7    | UK          | January 1965 (only UK available from 1965, but G7 balanced sample starts Jan 1973) |
| G7    | USA         | January 1973     |
| BRICS | Brazil      | February 1999    |
| BRICS | Russia      | February 1999    |
| BRICS | India       | February 1999    |
| BRICS | China       | February 1999    |
| BRICS | South Africa| January 1973 (but BRICS balanced sample starts Feb 1999) |

**Balanced sample requirement**: G7 analysis uses Jan 1973 – Sep 2020 (all 7 countries available). Adding BRICS restricts to Feb 1999 – Sep 2020 (Russia's data begins Feb 1999).

---

## 3. Preprocessing Pipeline

### Step 1 — Daily to Weekly Aggregation (Gold)
Average daily gold prices over each calendar week (Mon–Fri). Weeks with fewer than 3 trading days are excluded or interpolated.

### Step 2 — Daily to Weekly Aggregation (Stock Price-Dividend Ratios)
Take the end-of-week (Friday close) value, or average over the week. The paper uses averages over trading days (consistent with gold).

### Step 3 — Log Transformation
```
# Gold return
y_t = ln(gold_t) - ln(gold_{t-1})

# Log price-dividend ratio (input to LPPLS)
lpd_t = ln(price_t / dividend_t) = ln(price_t) - ln(dividend_t)
```

Note: The LPPLS model is fitted to `lpd_t = ln(P_t/D_t)`, consistent with the Campbell-Shiller (1988) present-value framework.

### Step 4 — Alignment
Align weekly gold returns `y_t` with weekly bubble indicators `x_{t,j}` on the same date index. Since stock markets and the gold market share trading days, no time-difference adjustment is needed at weekly frequency.

---

## 4. Predictor Matrix Construction

After running the Multi-Scale LPPLS CI on all countries, stack the indicators into a matrix:

```
X = [CI_short_pos, CI_short_neg, CI_medium_pos, CI_medium_neg, CI_long_pos, CI_long_neg]
    for each country
```

| Configuration | Shape of X                    |
|---------------|-------------------------------|
| G7 only       | (2489, 42)                    |
| G7 + BRICS    | (1120, 72)                    |

Lagged by 1 period (use `x_{t-1,j}` as predictor for `y_t`) to ensure no look-ahead bias.
