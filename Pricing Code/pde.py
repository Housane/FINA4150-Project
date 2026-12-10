"""Local vol Crank-Nicolson PDE engine for the accumulator.

Author: D. Allen
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from vol_surface import DAY, implied_vol


class LocalVolPDE:
    """Crank-Nicolson in x = ln(S / F(0,t)); U[:, 0] alive, U[:, 1] knocked out inside the guaranteed period."""

    def __init__(self, surface, forward, terms, discount, n_x=801, x_range=(-3.0, 1.5),
                 steps_per_day=8, rannacher=4):
        self.surface, self.forward, self.terms, self.discount = surface, forward, terms, discount
        self.x = np.linspace(*x_range, n_x)
        self.dx = self.x[1] - self.x[0]
        self.steps_per_day, self.rannacher = steps_per_day, rannacher
        self.dt = DAY / steps_per_day
        self.n_steps = int(terms.fixing_days[-1]) * steps_per_day

        lv = surface.local_vol((np.arange(self.n_steps) + 0.5) * self.dt)
        var = np.array([np.interp(self.x, surface.k_grid, row) for row in lv]) ** 2
        self.lo = 0.5 * var * (1 / self.dx ** 2 + 0.5 / self.dx)
        self.di = -var / self.dx ** 2
        self.up = 0.5 * var * (1 / self.dx ** 2 - 0.5 / self.dx)
        for coef in (self.lo, self.di, self.up):
            coef[:, [0, -1]] = 0.0

    def _step(self, s, U, theta):
        lo, di, up = self.lo[s], self.di[s], self.up[s]
        LU = np.zeros_like(U)
        LU[1:-1] = lo[1:-1, None] * U[:-2] + di[1:-1, None] * U[1:-1] + up[1:-1, None] * U[2:]
        k = theta * self.dt
        ab = np.zeros((3, self.x.size))
        ab[0, 2:] = -k * up[1:-1]
        ab[1] = 1 - k * di
        ab[2, :-2] = -k * lo[1:-1]
        return solve_banded((1, 1), ab, U + (1 - theta) * self.dt * LU)

    def _roll(self, jump):
        t = self.terms
        week_at = {int(d) * self.steps_per_day: w for w, d in enumerate(t.fixing_days, start=1)}
        U = jump(t.n_periods, np.zeros((self.x.size, 2)))
        damp = self.rannacher
        for s in range(self.n_steps - 1, -1, -1):
            U = self._step(s, U, 1.0 if damp > 0 else 0.5)
            damp -= 1
            if s in week_at and s > 0:
                U = jump(week_at[s], U)
                damp = self.rannacher
        return float(np.interp(0.0, self.x, U[:, 0]))

    def _ko_weight(self, week):
        """Cell-averaged KO indicator."""
        t = self.terms
        x_ko = np.log(t.ko_level * t.spot / self.forward(t.fixing_times[week - 1]))
        return np.clip((self.x - x_ko) / self.dx + 0.5, 0.0, 1.0)

    def _accumulator_jump(self, strike_pct, cash):
        t = self.terms
        fp = strike_pct * t.spot

        def jump(week, U):
            S = self.forward(t.fixing_times[week - 1]) * np.exp(self.x)
            live_shares = np.where(S >= fp, 1.0, t.gearing) * t.shares_per_week
            cf_live = cash(week, S, live_shares, fp)
            ko = self._ko_weight(week)
            if week <= t.guaranteed_periods:
                cf_1x = cash(week, S, np.full_like(S, t.shares_per_week), fp)
                after_ko = U[:, 1] if week < t.guaranteed_periods else 0.0
                u1 = cf_1x + after_ko
                u0 = ko * u1 + (1 - ko) * (cf_live + U[:, 0])
                return np.column_stack([u0, u1])
            cf_ko = cash(week, S, np.full_like(S, t.ko_week_shares), fp)
            u0 = ko * cf_ko + (1 - ko) * (cf_live + U[:, 0])
            return np.column_stack([u0, np.zeros_like(u0)])

        return jump

    def value(self, strike_pct=None):
        df = self.discount(self.terms.fixing_times)
        cash = lambda week, S, shares, fp: df[week - 1] * shares * (S - fp)
        return self._roll(self._accumulator_jump(strike_pct or self.terms.strike, cash))

    def expected_shares(self, strike_pct=None):
        cash = lambda week, S, shares, fp: shares
        return self._roll(self._accumulator_jump(strike_pct or self.terms.strike, cash))

    def prob_ko(self):
        def jump(week, U):
            ko = self._ko_weight(week)
            return np.column_stack([ko + (1 - ko) * U[:, 0], U[:, 1]])

        return self._roll(jump)

    def zero_cost_strike(self, lo=0.3, hi=1.3):
        return brentq(self.value, lo, hi, xtol=1e-7)

    def vanilla_iv(self, strike_pct, days):
        T, F = days * DAY, float(self.forward(days * DAY))
        K = strike_pct * self.forward.spot
        S = F * np.exp(self.x)
        is_call = K >= F
        U = (np.maximum(S - K, 0) if is_call else np.maximum(K - S, 0))[:, None]
        for i, s in enumerate(range(days * self.steps_per_day - 1, -1, -1)):
            U = self._step(s, U, 1.0 if i < self.rannacher else 0.5)
        return implied_vol(float(np.interp(0.0, self.x, U[:, 0])), F, K, T, is_call)
