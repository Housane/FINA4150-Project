"""Project 3 term sheet, accumulator payoff and the local vol Monte Carlo engine.

Author: D. Allen
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from vol_surface import DAY, implied_vol


@dataclass
class AccumulatorTerms:
    """Weekly ETH accumulator on a 24/7 ACT/365 calendar (13 weeks = 91 days, 1 ETH/day base)."""

    spot: float
    n_periods: int = 13
    period_days: int = 7
    shares_per_day: float = 1.0
    gearing: float = 2.0
    ko_level: float = 1.10
    guaranteed_periods: int = 3
    strike: float = 0.83

    @property
    def fixing_days(self):
        return np.arange(1, self.n_periods + 1) * self.period_days

    @property
    def fixing_times(self):
        return self.fixing_days * DAY

    @property
    def maturity(self):
        return self.fixing_times[-1]

    @property
    def shares_per_week(self):
        return self.period_days * self.shares_per_day

    @property
    def ko_week_shares(self):
        return (self.period_days - 1) * self.shares_per_day

    @property
    def base_shares(self):
        return self.n_periods * self.shares_per_week

    @property
    def max_shares(self):
        return self.n_periods * self.gearing * self.shares_per_week

    @property
    def notional(self):
        return self.base_shares * self.spot


def accumulator_cashflows(fixings, terms, strike_pct):
    """Weekly ETH deliveries and investor P&L per path; fixings has shape (n_paths, n_periods)."""
    fp = strike_pct * terms.spot
    ko = fixings >= terms.ko_level * terms.spot
    first_ko = np.where(ko.any(axis=1), ko.argmax(axis=1), terms.n_periods)
    period = np.arange(terms.n_periods)[None, :]
    fk = first_ko[:, None]
    g = terms.guaranteed_periods

    live_shares = np.where(fixings >= fp, 1.0, terms.gearing) * terms.shares_per_week
    shares = np.where(period < fk, live_shares, 0.0)
    shares = np.where((fk < g) & (period >= fk) & (period < g), terms.shares_per_week, shares)
    shares = np.where((fk >= g) & (period == fk), terms.ko_week_shares, shares)
    return shares, shares * (fixings - fp), first_ko


def simulate_paths(surface, forward, horizon_days, n_paths=100_000, steps_per_day=8, seed=7):
    """Local vol paths S_t = F(0,t) exp(x_t), log-Euler with antithetic normals; returns daily closes."""
    rng = np.random.default_rng(seed)
    dt = DAY / steps_per_day
    n_steps = horizon_days * steps_per_day
    half = n_paths // 2
    x = np.zeros(2 * half)
    daily = np.empty((x.size, horizon_days + 1))
    daily[:, 0] = forward.spot
    lv = surface.local_vol((np.arange(n_steps) + 0.5) * dt)

    for i in range(n_steps):
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        sig = np.interp(x, surface.k_grid, lv[i])
        x += -0.5 * sig ** 2 * dt + sig * np.sqrt(dt) * z
        if (i + 1) % steps_per_day == 0:
            day = (i + 1) // steps_per_day
            daily[:, day] = forward(day * DAY) * np.exp(x)
    return daily


class LocalVolMC:
    def __init__(self, surface, forward, terms, discount, n_paths=100_000, steps_per_day=8, seed=7):
        self.surface, self.forward, self.terms = surface, forward, terms
        self.daily = simulate_paths(surface, forward, int(terms.fixing_days[-1]), n_paths, steps_per_day, seed)
        self.fixings = self.daily[:, terms.fixing_days]
        self.df = discount(terms.fixing_times)

    def path_values(self, strike_pct=None):
        _, pnl, _ = accumulator_cashflows(self.fixings, self.terms, strike_pct or self.terms.strike)
        return pnl @ self.df

    def value(self, strike_pct=None):
        return float(self.path_values(strike_pct).mean())

    def value_with_error(self, strike_pct=None):
        pv = self.path_values(strike_pct)
        half = pv.size // 2
        pairs = 0.5 * (pv[:half] + pv[half:])
        return float(pv.mean()), float(pairs.std(ddof=1) / np.sqrt(half))

    def zero_cost_strike(self, lo=0.3, hi=1.3):
        return brentq(self.value, lo, hi, xtol=1e-7)

    def strike_error(self, fp):
        _, se = self.value_with_error(fp)
        slope = (self.value(fp + 0.005) - self.value(fp - 0.005)) / 0.01
        return se / abs(slope)

    def stats(self, strike_pct=None):
        t = self.terms
        shares, pnl, first_ko = accumulator_cashflows(self.fixings, t, strike_pct or t.strike)
        ko_by_week = np.bincount(first_ko, minlength=t.n_periods + 1)[:t.n_periods] / first_ko.size
        return {
            "expected_shares": float(shares.sum(axis=1).mean()),
            "prob_ko": float((first_ko < t.n_periods).mean()),
            "expected_life_weeks": float(np.minimum(np.maximum(first_ko + 1, t.guaranteed_periods),
                                                    t.n_periods).mean()),
            "prob_geared": float((shares > t.shares_per_week).any(axis=1).mean()),
            "ko_by_week": ko_by_week,
            "shares": shares.sum(axis=1),
            "pv": pnl @ self.df,
        }

    def vanilla_iv(self, strike_pct, days):
        T, F = days * DAY, float(self.forward(days * DAY))
        K = strike_pct * self.forward.spot
        S = self.daily[:, days]
        is_call = K >= F
        payoff = np.maximum(S - K, 0) if is_call else np.maximum(K - S, 0)
        return implied_vol(payoff.mean(), F, K, T, is_call)
