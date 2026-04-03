"""
LPPLS filter conditions.

After fitting, a fit is "qualified" only if ALL conditions hold:
  1. m in [0.01, 0.99]
  2. omega in [2, 15]
  3. tc in [max(t2-60, t2-0.5*(t2-t1)), min(252, t2+0.5*(t2-t1))]
     Note: tc bounds are relative to the observation window; 252 is the upper bound
     expressed as an offset from t2 (up to 1 trading year ahead).
  4. O = (omega / 2*pi) * ln((tc-t1)/(tc-t2)) > 2.5
  5. D = m*|B| / (omega*|C|) > 0.5  where |C| = sqrt(C1^2 + C2^2)

Positive bubble: B < 0 (super-exponential growth, crash expected)
Negative bubble: B > 0 (super-exponential decline, rally expected)
"""

import math


def is_qualified(
    fit: dict,
    t1: float,
    t2: float,
    m_bounds: tuple = (0.01, 0.99),
    omega_bounds: tuple = (2.0, 15.0),
    min_oscillations: float = 2.5,
    min_damping: float = 0.5,
) -> bool:
    """
    Check whether a LPPLS fit result passes all filter conditions.

    Parameters
    ----------
    fit : dict from lppls.model.fit_lppls (must have keys tc, m, omega, B, C1, C2)
    t1 : start index of the fitting window
    t2 : end index of the fitting window
    m_bounds, omega_bounds : parameter bounds
    min_oscillations : minimum value for O statistic (default 2.5)
    min_damping : minimum value for D statistic (default 0.5)

    Returns
    -------
    bool
    """
    if fit is None:
        return False

    tc = fit["tc"]
    m = fit["m"]
    omega = fit["omega"]
    B = fit["B"]
    C1 = fit["C1"]
    C2 = fit["C2"]

    # 1. m bounds
    if not (m_bounds[0] <= m <= m_bounds[1]):
        return False

    # 2. omega bounds
    if not (omega_bounds[0] <= omega <= omega_bounds[1]):
        return False

    # 3. tc bounds
    dt = t2 - t1
    tc_lo = max(t2 - 60, t2 - 0.5 * dt)
    tc_hi = min(t2 + 252, t2 + 0.5 * dt)
    if not (tc_lo <= tc <= tc_hi):
        return False

    # 4. Number of oscillations O
    tc_minus_t1 = tc - t1
    tc_minus_t2 = tc - t2
    if tc_minus_t1 <= 0 or tc_minus_t2 <= 0:
        return False
    O = (omega / (2 * math.pi)) * math.log(tc_minus_t1 / tc_minus_t2)
    if O <= min_oscillations:
        return False

    # 5. Damping ratio D
    abs_C = math.sqrt(C1 ** 2 + C2 ** 2)
    if abs_C == 0 or omega == 0:
        return False
    D = (m * abs(B)) / (omega * abs_C)
    if D <= min_damping:
        return False

    return True


def classify_bubble(fit: dict, t1: float, t2: float) -> str | None:
    """
    Classify a qualified fit as 'positive' or 'negative' bubble.

    Returns
    -------
    'positive' if B < 0 (crash expected)
    'negative' if B > 0 (rally expected)
    None if not qualified
    """
    if not is_qualified(fit, t1, t2):
        return None
    return "positive" if fit["B"] < 0 else "negative"
