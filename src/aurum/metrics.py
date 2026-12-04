"""Institutional portfolio risk, performance, and position-sizing analytics.

Adapted in formulation from quantopian/empyrical (Apache-2.0 License) with
zero external runtime dependencies and strict finite-input validation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _validate_returns(returns: Sequence[float]) -> list[float]:
    vals: list[float] = []
    for r in returns:
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r):
            raise ValueError('returns must contain finite real numbers')
        vals.append(float(r))
    return vals


def _require_positive(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


def max_drawdown(returns: Sequence[float]) -> float:
    """Maximum peak-to-trough drawdown as a non-positive fraction (empyrical convention)."""
    vals = _validate_returns(returns)
    if not vals:
        return 0.0
    wealth = 1.0
    peak = 1.0
    worst = 0.0
    for r in vals:
        wealth *= 1.0 + r
        if wealth > peak:
            peak = wealth
        if peak > 0.0:
            dd = (wealth - peak) / peak
            if dd < worst:
                worst = dd
    return worst


def annual_volatility(
    returns: Sequence[float],
    periods_per_year: float = 365.0,
) -> float:
    """Annualized sample volatility (ddof=1)."""
    vals = _validate_returns(returns)
    ppy = _require_positive('periods_per_year', periods_per_year)
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    var = sum((r - mean) ** 2 for r in vals) / (n - 1)
    return math.sqrt(var) * math.sqrt(ppy)


def downside_risk(
    returns: Sequence[float],
    required_return: float = 0.0,
    periods_per_year: float = 365.0,
) -> float:
    """Annualized downside semi-deviation over all N observations (empyrical convention)."""
    vals = _validate_returns(returns)
    ppy = _require_positive('periods_per_year', periods_per_year)
    if isinstance(required_return, bool) or not math.isfinite(required_return):
        raise ValueError('required_return must be finite')
    n = len(vals)
    if n == 0:
        return 0.0
    sq_down = sum(min(0.0, r - required_return) ** 2 for r in vals)
    return math.sqrt(sq_down / n) * math.sqrt(ppy)


def sharpe_ratio(
    returns: Sequence[float],
    risk_free: float = 0.0,
    periods_per_year: float = 365.0,
) -> float:
    """Annualized Sharpe ratio (mean excess return / sample std) * sqrt(periods_per_year)."""
    vals = _validate_returns(returns)
    ppy = _require_positive('periods_per_year', periods_per_year)
    if isinstance(risk_free, bool) or not math.isfinite(risk_free):
        raise ValueError('risk_free must be finite')
    n = len(vals)
    if n < 2:
        return 0.0
    excess = [r - risk_free for r in vals]
    mean_ex = sum(excess) / n
    var = sum((x - mean_ex) ** 2 for x in excess) / (n - 1)
    std = math.sqrt(var)
    if std == 0.0:
        return 0.0
    return (mean_ex / std) * math.sqrt(ppy)


def sortino_ratio(
    returns: Sequence[float],
    required_return: float = 0.0,
    periods_per_year: float = 365.0,
) -> float:
    """Annualized Sortino ratio using full-sample downside semi-deviation."""
    vals = _validate_returns(returns)
    ppy = _require_positive('periods_per_year', periods_per_year)
    if isinstance(required_return, bool) or not math.isfinite(required_return):
        raise ValueError('required_return must be finite')
    if not vals:
        return 0.0
    mean_ex = sum(r - required_return for r in vals) / len(vals)
    ds = downside_risk(vals, required_return=required_return, periods_per_year=ppy)
    if ds == 0.0:
        return 0.0
    return (mean_ex * ppy) / ds


def cagr(returns: Sequence[float], periods_per_year: float = 365.0) -> float:
    """Compound Annual Growth Rate from periodic returns."""
    vals = _validate_returns(returns)
    ppy = _require_positive('periods_per_year', periods_per_year)
    if not vals:
        return 0.0
    wealth = 1.0
    for r in vals:
        wealth *= 1.0 + r
    if wealth <= 0.0:
        return -1.0
    years = len(vals) / ppy
    return float(math.pow(wealth, 1.0 / years) - 1.0)


def calmar_ratio(returns: Sequence[float], periods_per_year: float = 365.0) -> float:
    """Calmar ratio = CAGR / |max_drawdown|."""
    vals = _validate_returns(returns)
    ppy = _require_positive('periods_per_year', periods_per_year)
    if not vals:
        return 0.0
    mdd = max_drawdown(vals)
    if mdd >= 0.0:
        return 0.0
    return cagr(vals, periods_per_year=ppy) / abs(mdd)


def value_at_risk(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Historical Value at Risk at the (1 - confidence) lower tail quantile."""
    vals = _validate_returns(returns)
    if not 0.0 < confidence < 1.0:
        raise ValueError('confidence must lie strictly in (0, 1)')
    if not vals:
        return 0.0
    ordered = sorted(vals)
    alpha = 1.0 - confidence
    pos = alpha * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def conditional_value_at_risk(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Historical Expected Shortfall (CVaR): mean return at or below the VaR threshold."""
    vals = _validate_returns(returns)
    if not 0.0 < confidence < 1.0:
        raise ValueError('confidence must lie strictly in (0, 1)')
    if not vals:
        return 0.0
    var_cut = value_at_risk(vals, confidence=confidence)
    tail = [r for r in vals if r <= var_cut]
    return sum(tail) / len(tail) if tail else var_cut


def volatility_target_weight(
    returns: Sequence[float],
    target_annual_vol: float,
    max_weight: float = 1.0,
    periods_per_year: float = 365.0,
) -> float:
    """Volatility-targeted position weight min(max_weight, target_vol / realized_vol)."""
    target_v = _require_positive('target_annual_vol', target_annual_vol)
    max_w = _require_positive('max_weight', max_weight)
    realized = annual_volatility(returns, periods_per_year=periods_per_year)
    if realized <= 0.0:
        return 0.0
    return min(max_w, target_v / realized)


def fractional_kelly_fraction(
    win_rate: float,
    payoff: float,
    kelly_scale: float = 0.25,
    max_fraction: float = 0.25,
) -> float:
    """Fractional Kelly criterion scale * (p * b - (1 - p)) / b bounded to [0, max_fraction]."""
    if isinstance(win_rate, bool) or not math.isfinite(win_rate) or not 0.0 < win_rate < 1.0:
        raise ValueError('win_rate must lie strictly in (0, 1)')
    b = _require_positive('payoff', payoff)
    scale = _require_positive('kelly_scale', kelly_scale)
    cap = _require_positive('max_fraction', max_fraction)
    full_kelly = (win_rate * b - (1.0 - win_rate)) / b
    if full_kelly <= 0.0:
        return 0.0
    return min(cap, full_kelly * scale)


def rolling_pearson_correlation(
    series_a: Sequence[float],
    series_b: Sequence[float],
) -> float:
    """Empirical Pearson correlation coefficient between two equal-length return series."""
    a = _validate_returns(series_a)
    b = _validate_returns(series_b)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError('series must have equal length >= 2')
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    denom = math.sqrt(var_a * var_b)
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))
