"""Dual-engine analysis: local vol PDE (primary) cross-referenced against local vol Monte Carlo.

Author: D. Allen
"""
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from accumulator import LocalVolMC
from pde import LocalVolPDE
from vol_surface import black


class DualEngine:
    def __init__(self, surface, forward, terms, discount, n_paths=100_000, seed=7):
        self.surface, self.forward, self.discount = surface, forward, discount
        self.n_paths, self.seed = n_paths, seed
        self.pde = self.make_pde(terms=terms)
        self.fp = self.pde.zero_cost_strike()
        self.terms = replace(terms, strike=self.fp)
        self.pde.terms = self.terms
        self.mc = self.make_mc()
        self.fp_mc = self.mc.zero_cost_strike()

    def make_pde(self, surface=None, forward=None, terms=None, discount=None, **kw):
        return LocalVolPDE(surface or self.surface, forward or self.forward, terms or self.terms,
                           discount or self.discount, **kw)

    def make_mc(self, surface=None, forward=None, terms=None, discount=None, **kw):
        kw.setdefault("n_paths", self.n_paths)
        kw.setdefault("seed", self.seed)
        return LocalVolMC(surface or self.surface, forward or self.forward, terms or self.terms,
                          discount or self.discount, **kw)

    def greeks(self, make, h=0.01):
        """Bump and revalue at the common FP: sticky-moneyness spot, +1 vol parallel, 1 vol/sd skew."""
        S = self.forward.spot
        value = lambda **kw: make(**kw).value(self.fp)
        v0 = value()
        up = value(forward=self.forward.with_spot(S * (1 + h)))
        dn = value(forward=self.forward.with_spot(S * (1 - h)))
        return {
            "pv": v0,
            "delta_eth": (up - dn) / (2 * h * S),
            "gamma_eth_per_1pct": (up - 2 * v0 + dn) / (h * S) ** 2 * S * 0.01,
            "vega_per_vol": value(surface=self.surface.bumped(vol_shift=0.01)) - v0,
            "skew_per_vol_per_sd": value(surface=self.surface.bumped(skew_shift=-0.01)) - v0,
        }

    def crossref(self):
        g_pde, g_mc = self.greeks(self.make_pde), self.greeks(self.make_mc)
        st = self.mc.stats(self.fp)
        pv_mc, pv_se = self.mc.value_with_error(self.fp)
        rows = [
            ("Zero-cost FP (% of spot)", self.fp, self.fp_mc, self.mc.strike_error(self.fp_mc)),
            ("Investor PV at common FP (USDT)", self.pde.value(self.fp), pv_mc, pv_se),
            ("Expected ETH accumulated", self.pde.expected_shares(self.fp), st["expected_shares"], np.nan),
            ("Probability of KO", self.pde.prob_ko(), st["prob_ko"], np.nan),
            ("Delta (ETH)", g_pde["delta_eth"], g_mc["delta_eth"], np.nan),
            ("Gamma (ETH per 1% spot)", g_pde["gamma_eth_per_1pct"], g_mc["gamma_eth_per_1pct"], np.nan),
            ("Vega (USDT per +1 vol)", g_pde["vega_per_vol"], g_mc["vega_per_vol"], np.nan),
            ("Skew (USDT per 1 vol/sd steeper)", g_pde["skew_per_vol_per_sd"], g_mc["skew_per_vol_per_sd"], np.nan),
        ]
        table = pd.DataFrame(rows, columns=["metric", "pde", "mc", "mc_std_error"])
        table["difference"] = table.mc - table.pde
        return table, g_pde

    def no_ko_check(self):
        """Closed-form zero-cost FP without KO: 7 forwards minus 7 extra puts per week."""
        t = replace(self.terms, ko_level=100.0)
        times, F = t.fixing_times, self.forward(t.fixing_times)
        df = self.discount(times)

        def strip(k_pct):
            K = k_pct * t.spot
            vols = np.array([float(self.surface.implied_vol_strike(T, K)) for T in times])
            weekly_cf = t.shares_per_week * ((F - K) - (t.gearing - 1) * black(F, K, times, vols, False))
            return float(np.sum(df * weekly_cf))

        closed = brentq(strip, 0.3, 1.5)
        pde, mc = self.make_pde(terms=t), self.mc
        mc.terms = t
        fp_mc = mc.zero_cost_strike(0.3, 1.5)
        mc.terms = self.terms
        fp_pde = pde.zero_cost_strike(0.3, 1.5)
        return pd.DataFrame([{"check": "No KO, 2x gearing: 7 forwards - 7 extra puts per week",
                              "closed_form_fp": closed, "pde_fp": fp_pde, "mc_fp": fp_mc,
                              "pde_diff_bp": (fp_pde - closed) * 1e4, "mc_diff_bp": (fp_mc - closed) * 1e4}])

    def vanilla_check(self, days=(14, 28, 50, 78, 91), strikes=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2)):
        rows = []
        for d in days:
            for kp in strikes:
                mkt = float(self.surface.implied_vol_strike(d / 365, kp * self.forward.spot))
                rows.append({"days": d, "strike_pct": kp, "market_iv": mkt, "pde_iv": self.pde.vanilla_iv(kp, d),
                             "mc_iv": self.mc.vanilla_iv(kp, d)})
        out = pd.DataFrame(rows)
        out["pde_err_vols"] = 100 * (out.pde_iv - out.market_iv)
        out["mc_err_vols"] = 100 * (out.mc_iv - out.market_iv)
        return out

    def termsheet_sensitivity(self):
        cases = [("Base case", {})]
        cases += [(f"KO {round(k * 100)}%", {"ko_level": k}) for k in (1.05, 1.15, 1.20, 1.30)]
        cases += [(f"Gearing {g:g}x", {"gearing": g}) for g in (1.0, 1.5, 3.0)]
        cases += [(f"Guaranteed {g} weeks", {"guaranteed_periods": g}) for g in (0, 6)]
        rows = []
        for name, change in cases:
            terms = replace(self.terms, **change)
            self.pde.terms = self.mc.terms = terms
            fp_pde, fp_mc = self.pde.zero_cost_strike(), self.mc.zero_cost_strike()
            rows.append({"case": name, "fp_pde": fp_pde, "fp_mc": fp_mc, "change_vs_base": fp_pde - self.fp,
                         "engine_diff_bp": (fp_mc - fp_pde) * 1e4, "prob_ko": self.pde.prob_ko(),
                         "expected_shares": self.pde.expected_shares(fp_pde)})
        self.pde.terms = self.mc.terms = self.terms
        return pd.DataFrame(rows)

    def market_scenarios(self):
        cases = [("Base case", {})]
        cases += [(f"Parallel vol {dv * 100:+.0f} vols", {"surface": self.surface.bumped(vol_shift=dv)})
                  for dv in (-0.10, -0.05, 0.05, 0.10)]
        cases += [("Put skew 3 vols/sd steeper", {"surface": self.surface.bumped(skew_shift=-0.03)}),
                  ("Put skew 3 vols/sd flatter", {"surface": self.surface.bumped(skew_shift=0.03)}),
                  ("No futures carry", {"forward": self.forward.without_carry()}),
                  ("SOFR OIS -100bp", {"discount": self.discount.shifted(-100)}),
                  ("SOFR OIS +100bp", {"discount": self.discount.shifted(100)})]
        rows = []
        for name, kw in cases:
            pde, mc = self.make_pde(**kw), self.make_mc(**kw)
            fp_pde, fp_mc = pde.zero_cost_strike(), mc.zero_cost_strike()
            pv = pde.value(self.fp)
            rows.append({"scenario": name, "fp_pde": fp_pde, "fp_mc": fp_mc, "change_vs_base": fp_pde - self.fp,
                         "engine_diff_bp": (fp_mc - fp_pde) * 1e4, "investor_pv_at_base_fp": pv,
                         "pv_pct_notional": pv / self.terms.notional})
        return pd.DataFrame(rows)

    def spot_ladder(self, shocks=(-0.30, -0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.08, 0.10)):
        rows = []
        for s in shocks:
            fwd = self.forward.with_spot(self.forward.spot * (1 + s))
            sticky_k = self.surface.bumped(k_shift=np.log(1 + s)) if s else self.surface
            rows.append({"spot_shock": s, "spot": fwd.spot,
                         "pv_pde_sticky_moneyness": self.make_pde(forward=fwd).value(self.fp),
                         "pv_pde_sticky_strike": self.make_pde(forward=fwd, surface=sticky_k).value(self.fp),
                         "pv_mc_sticky_moneyness": self.make_mc(forward=fwd).value(self.fp)})
        ladder = pd.DataFrame(rows)
        ladder["delta_pde_eth"] = np.gradient(ladder.pv_pde_sticky_moneyness, ladder.spot)
        ladder["delta_mc_eth"] = np.gradient(ladder.pv_mc_sticky_moneyness, ladder.spot)
        ladder["pv_pct_notional"] = ladder.pv_pde_sticky_moneyness / self.terms.notional
        return ladder

    def value_curve(self, strikes=np.linspace(0.70, 1.00, 31)):
        return pd.DataFrame({"fp": strikes, "pv_pde": [self.pde.value(s) for s in strikes],
                             "pv_mc": [self.mc.value(s) for s in strikes]})

    def mc_convergence(self, path_counts=(10_000, 25_000, 50_000, 100_000, 200_000), seeds=(1, 2, 3)):
        rows = []
        for n in path_counts:
            fps = [self.make_mc(n_paths=n, seed=s).zero_cost_strike() for s in seeds]
            rows.append({"paths": n, "fp_mean": np.mean(fps), "fp_min": min(fps), "fp_max": max(fps),
                         "vs_pde_bp": (np.mean(fps) - self.fp) * 1e4})
        return pd.DataFrame(rows)

    def pde_convergence(self, grids=((201, 2), (401, 4), (801, 8), (1601, 16))):
        rows = []
        for n_x, spd in grids:
            fp = self.make_pde(n_x=n_x, steps_per_day=spd).zero_cost_strike()
            rows.append({"n_x": n_x, "steps_per_day": spd, "fp": fp, "vs_base_bp": (fp - self.fp) * 1e4})
        return pd.DataFrame(rows)


def realized_vs_implied(daily, dvol):
    hist = daily.copy()
    hist["date"] = pd.to_datetime(hist.date)
    ret = np.log(hist.close).diff()
    for w in (30, 90):
        hist[f"rv_{w}d"] = ret.rolling(w).std() * np.sqrt(365)
    dv = dvol.assign(date=pd.to_datetime(dvol.date), dvol=dvol.dvol / 100)
    return hist.merge(dv, on="date", how="left")
