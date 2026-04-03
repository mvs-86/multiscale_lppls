# Multi-Scale LPPLS Confidence Indicator Specification

Source: Gabauer et al. (2022), Section 2.2; Sornette et al. (2015); Demirer et al. (2019)

---

## 1. Concept

The LPPLS Confidence Indicator (LPPLS-CI) measures how consistently the LPPLS model finds qualified bubble fits across many overlapping time windows ending at a given date `t2`. A higher CI means more windows exhibit LPPLS bubble signatures, implying a more reliable bubble signal.

---

## 2. Window Construction

For each endpoint `t2` in the time series (stepped at 5 trading days for weekly resolution):

- Sweep starting point `t1` from `t2 - dt_max` to `t2 - dt_min`, stepping by **2 trading days**.
- Fit the LPPLS model to the subseries `[t1, t2]`.
- Check if the fit passes all filter conditions.

Three time scales are defined by the window length `dt = t2 - t1`:

| Scale       | `dt` range (trading days) | Number of windows |
|-------------|---------------------------|-------------------|
| Short-term  | [30, 90]                  | (90 - 30) / 2 = 30   |
| Medium-term | [90, 300]                 | (300 - 90) / 2 = 105  |
| Long-term   | [300, 745]                | (745 - 300) / 2 = 223 |

---

## 3. Filter Conditions

After fitting `{t̂c, m̂, ω̂, Â, B̂, Ĉ1, Ĉ2}`, a fit is **qualified** only if ALL of the following hold:

### Parameter bounds
```
m  ∈ [0.01, 0.99]
ω  ∈ [2, 15]
```

### Critical time constraint
```
tc ∈ [max(t2 - 60,  t2 - 0.5·(t2 - t1)),
       min(252,      t2 + 0.5·(t2 - t1))]
```
This ensures `tc` is not too far outside the observation window.

### Number of oscillations (O)
```
O = (ω / 2π) · ln((tc - t1) / (tc - t2))  >  2.5
```
Ensures at least 2.5 complete log-periodic oscillations are present in the window.

### Damping ratio (D)
```
D = (m · |B|) / (ω · |C|)  >  0.5
```
where `|C| = sqrt(C1² + C2²)`.

Ensures the power-law component dominates the oscillatory component (adequate damping).

---

## 4. Indicator Construction

For each endpoint `t2` and each scale, compute separately for positive and negative bubbles:

```
CI_positive(t2, scale) = (# qualified fits with B̂ < 0) / (total windows for scale)
CI_negative(t2, scale) = (# qualified fits with B̂ > 0) / (total windows for scale)
```

Each CI value is in `[0, 1]`. This yields **6 indicator series per country** (3 scales × 2 signs).

---

## 5. Output

For each of the 12 countries (7 G7 + 5 BRICS), the pipeline produces:

| Series name pattern              | Description                                |
|----------------------------------|--------------------------------------------|
| `{country}_short_pos`            | Short-term positive bubble indicator       |
| `{country}_short_neg`            | Short-term negative bubble indicator       |
| `{country}_medium_pos`           | Medium-term positive bubble indicator      |
| `{country}_medium_neg`           | Medium-term negative bubble indicator      |
| `{country}_long_pos`             | Long-term positive bubble indicator        |
| `{country}_long_neg`             | Long-term negative bubble indicator        |

**G7 dataset**: 42 indicator series × ~2489 weekly observations (Jan 1973 – Sep 2020)  
**G7 + BRICS dataset**: 72 indicator series × ~1120 weekly observations (Feb 1999 – Sep 2020)

---

## 6. Implementation Notes

- The outer loop iterates over `t2` (every 5 trading days).
- The inner loop iterates over `t1` (every 2 trading days within the scale's `dt` range).
- Use vectorized linear algebra for the 4×4 matrix solve (eq. 6 in `lppls_model.md`).
- Run multiple SLSQP restarts per window to escape local minima.
- This is computationally intensive: parallelize over `t2` using `multiprocessing` or `joblib`.
