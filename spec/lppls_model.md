# LPPLS Model Specification

Source: Gabauer et al. (2022), Section 2.1; Filimonov & Sornette (2013)

---

## 1. Original Formulation

The LPPLS model describes the expected log price of an asset approaching a critical time `tc`:

```
E[ln p(t)] = A + B(tc - t)^m + C(tc - t)^m · cos(ω · ln(tc - t) - φ)     (1)
```

| Parameter | Meaning |
|-----------|---------|
| `tc`      | Critical time — expected date of bubble termination (crash or rally end) |
| `A`       | Expected log-value of the time series at `tc` |
| `B`       | Amplitude of the power-law acceleration (B < 0 for positive bubble, B > 0 for negative) |
| `C`       | Relative magnitude of the log-periodic oscillations |
| `m`       | Exponent of the power-law growth |
| `ω`       | Angular frequency of the log-periodic oscillations |
| `φ`       | Phase shift parameter |

---

## 2. Filimonov-Sornette Reparametrization

To reduce calibration complexity, the phase shift `φ` is eliminated and `C` is expanded:

```
C1 = C · cos(φ)
C2 = C · sin(φ)     (so that |C| = sqrt(C1² + C2²))
```

The model becomes:

```
E[ln p(t)] = A + B·f + C1·g + C2·h                                          (2)
```

where the basis functions are:

```
f = (tc - t)^m
g = (tc - t)^m · cos[ω · ln(tc - t)]
h = (tc - t)^m · sin[ω · ln(tc - t)]
```

This separates the parameters into:
- **3 nonlinear**: `{tc, m, ω}`
- **4 linear**: `{A, B, C1, C2}`

---

## 3. Cost Function

Given `N` observations `{τi, ln p(τi)}`, the sum of squared residuals is:

```
F(tc, m, ω, A, B, C1, C2) = Σ_{i=1}^{N} [ln p(τi) - A - B·fi - C1·gi - C2·hi]²   (3)
```

---

## 4. Analytical Solution for Linear Parameters

For fixed nonlinear parameters `{tc, m, ω}`, the linear parameters minimize (3) analytically via the normal equations:

```
⎛  N      Σfi     Σgi     Σhi  ⎞ ⎛ Â  ⎞   ⎛  Σ ln pi        ⎞
⎜  Σfi    Σfi²    Σfi·gi  Σfi·hi⎟ ⎜ B̂  ⎟ = ⎜  Σ fi · ln pi  ⎟    (6)
⎜  Σgi    Σfi·gi  Σgi²    Σgi·hi⎟ ⎜ Ĉ1 ⎟   ⎜  Σ gi · ln pi  ⎟
⎝  Σhi    Σfi·hi  Σgi·hi  Σhi² ⎠ ⎝ Ĉ2 ⎠   ⎝  Σ hi · ln pi  ⎠
```

Solve with `numpy.linalg.solve` (or `lstsq` for numerical stability).

This defines the profiled cost:

```
F1(tc, m, ω) = min_{A,B,C1,C2} F(tc, m, ω, A, B, C1, C2)                   (4)
             = F(tc, m, ω, Â, B̂, Ĉ1, Ĉ2)
```

---

## 5. Nonlinear Optimization

The nonlinear parameters are estimated by:

```
{t̂c, m̂, ω̂} = argmin_{tc, m, ω} F1(tc, m, ω)                               (7)
```

**Algorithm**: Sequential Least Squares Programming (SLSQP) via `scipy.optimize.minimize(method='SLSQP')`.

To avoid local minima, use multiple random starting points for `{tc, m, ω}` within their search bounds (defined by filter conditions below). Take the solution with the lowest `F1`.

---

## 6. Bubble Sign Convention

| Condition | Bubble Type      | Interpretation                             |
|-----------|------------------|--------------------------------------------|
| `B̂ < 0`  | Positive bubble  | Super-exponential growth → crash expected  |
| `B̂ > 0`  | Negative bubble  | Super-exponential decline → rally expected |
