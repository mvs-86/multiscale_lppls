"""Unit tests for lppls/filters.py."""

import math
import pytest
from lppls.filters import is_qualified, classify_bubble


def make_fit(tc=50.0, m=0.5, omega=6.0, A=10.0, B=-0.5, C1=0.01, C2=0.005):
    return dict(tc=tc, m=m, omega=omega, A=A, B=B, C1=C1, C2=C2, ssr=0.0, success=True)


# t1=1, t2=48 => dt=47; tc=50 satisfies all conditions with these params:
#   tc_bounds=[24.5, 71.5], tc=50 in range ✓
#   O=(6/2pi)*ln(49/2)=3.055 > 2.5 ✓
#   D=0.5*0.5/(6*|C|)=3.73 > 0.5 ✓ (with C1=0.01, C2=0.005, |C|≈0.0112)
T1, T2 = 1.0, 48.0


def test_qualified_valid_fit():
    fit = make_fit(tc=50.0, m=0.5, omega=6.0, B=-0.5, C1=0.01, C2=0.005)
    assert is_qualified(fit, T1, T2)


def test_none_fit_fails():
    assert not is_qualified(None, T1, T2)


def test_m_out_of_bounds_low():
    fit = make_fit(m=0.001)  # below 0.01
    assert not is_qualified(fit, T1, T2)


def test_m_out_of_bounds_high():
    fit = make_fit(m=1.0)  # above 0.99
    assert not is_qualified(fit, T1, T2)


def test_omega_out_of_bounds():
    fit = make_fit(omega=1.5)  # below 2
    assert not is_qualified(fit, T1, T2)


def test_tc_too_far_in_past():
    # tc_lo = max(48-60, 48-23.5) = max(-12, 24.5) = 24.5
    fit = make_fit(tc=20.0)  # below tc_lo=24.5
    assert not is_qualified(fit, T1, T2)


def test_tc_too_far_in_future():
    # tc_hi = min(48+252, 48+23.5) = min(300, 71.5) = 71.5
    fit = make_fit(tc=80.0)  # above tc_hi=71.5
    assert not is_qualified(fit, T1, T2)


def test_insufficient_oscillations():
    # Use omega=2 (minimum allowed) with small window: O will be low
    # t1=1, t2=48, tc=50, omega=2
    # O = (2/2pi) * ln((50-1)/(50-48)) = 0.3183 * ln(24.5) = 0.3183 * 3.199 = 1.018 < 2.5
    fit = make_fit(tc=50.0, omega=2.0)
    O = (2.0 / (2 * math.pi)) * math.log((50.0 - 1.0) / (50.0 - 48.0))
    assert O < 2.5  # confirm our expectation
    assert not is_qualified(fit, 1.0, 48.0)


def test_sufficient_oscillations():
    # t1=1, t2=48, tc=50, omega=6 -> O=3.054 > 2.5
    fit = make_fit(tc=50.0, omega=6.0)
    O = (6.0 / (2 * math.pi)) * math.log((50.0 - 1.0) / (50.0 - 48.0))
    assert O > 2.5
    assert is_qualified(fit, T1, T2)


def test_insufficient_damping():
    # D = m*|B|/(omega*|C|); make |C| huge so D < 0.5
    fit = make_fit(tc=50.0, m=0.5, omega=6.0, B=-0.5, C1=10.0, C2=10.0)
    # D = 0.5*0.5/(6*sqrt(200)) ≈ 0.003 < 0.5
    assert not is_qualified(fit, T1, T2)


def test_classify_bubble_positive():
    fit = make_fit(tc=50.0, B=-0.5)
    result = classify_bubble(fit, T1, T2)
    assert result == "positive"


def test_classify_bubble_negative():
    fit = make_fit(tc=50.0, B=0.5)
    result = classify_bubble(fit, T1, T2)
    assert result == "negative"


def test_classify_bubble_none_on_unqualified():
    assert classify_bubble(None, T1, T2) is None
