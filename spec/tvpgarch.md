# TVPGARCH Volatility Model Specification

Source: Gabauer et al. (2022), Section 2.4; Karmakar & Roy (2021); Karmakar et al. (2021a, 2021b)

---

## 1. Model

The Time-Varying Parameter GARCH(1,1) model assumes:

```
y_t ~ N(0, σ_t²)

σ_t² = α0(t/n) + α1(t/n) · y²_{t-1} + β1(t/n) · σ²_{t-1}                  (8)
```

where `n` is the total sample size and the three coefficient functions `α0(·)`, `α1(·)`, `β1(·)` vary smoothly over normalized time `t/n ∈ [0, 1]`.

The model reduces to the standard constant-parameter GARCH(1,1) when all three functions are constant.

---

## 2. Estimation via Local MLE with Epanechnikov Kernel

The parameter vector `θ(t) = (α0, α1, β1)` at rescaled time point `t ∈ [0, 1]` is estimated by:

```
θ̂_{bn}(t) = argmin_{θ ∈ Θ} Σ_{i=1}^{n} K((t - i/n) / bn) · ℓ(y_i, X_i, θ)    (9)
```

where:
- `bn ∈ [0, 1]` is the bandwidth (controls the smoothness of the time-varying estimates)
- `K(·)` is the **Epanechnikov kernel**
- `ℓ(·)` is the negative GARCH log-likelihood contribution

### Epanechnikov Kernel

```
K(u) = 0.75 · (1 - u²) · 1(|u| ≤ 1)
```

Observations far from `t` are down-weighted; those outside bandwidth `bn` contribute zero weight.

### Negative Log-Likelihood Contribution

For the GARCH(1,1) structure, the contribution of observation `i` is:

```
ℓ(y_i, X_i, θ') = (1/2) · log(σ_i²) + y_i² / σ_i²

where  σ_i² = α0 + α1 · y²_{i-1} + β1 · σ²_{i-1}
```

Note: `X_i = y_{i-1}` (the lagged return) is the only covariate in the univariate GARCH setting.

---

## 3. Constraints

The GARCH parameter space `Θ` must satisfy:

```
α0 > 0
α1 ≥ 0
β1 ≥ 0
α1 + β1 < 1    (covariance stationarity condition)
```

These are enforced as constraints in the local optimization at each `t`.

---

## 4. Bandwidth Selection

The bandwidth `bn` controls the trade-off between bias and variance of the time-varying estimates. The paper follows Karmakar et al. (2021a):

- Use a data-driven bandwidth selection (cross-validation on the local likelihood).
- Alternatively, use a fixed `bn` such that the effective local window spans approximately 2–4 years of data as a starting point.

---

## 5. Computing the Volatility Series

Once `θ̂_{bn}(t)` is estimated at each rescaled time `t = i/n`:

1. Initialize `σ_1² = α0(1/n) / (1 - α1(1/n) - β1(1/n))` (unconditional variance).
2. Iterate forward:
   ```
   σ_t² = α̂0(t/n) + α̂1(t/n) · y²_{t-1} + β̂1(t/n) · σ²_{t-1}
   ```

The resulting series `{σ̂_t²}` is the **conditional variance** (volatility²) of gold returns at each week.

---

## 6. Usage in Forecasting

The estimated volatility series replaces `y_t` (gold returns) as the dependent variable in the LASSO forecasting model (Section 2.3 of the paper). The same LASSO + block-mean residual correction procedure is then applied to forecast volatility. The AR(1) benchmark for volatility forecasting uses `σ̂_t²` as the target series.
