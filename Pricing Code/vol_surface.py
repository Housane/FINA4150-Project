"""Forward curve, SVI implied vol surface and Dupire local vol for ETH options.

Author: D. Allen
"""
import json
from dataclasses import dataclass, astuple
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

DAY = 1 / 365


def black(F, K, T, vol, is_call=True):
    sd = np.maximum(vol * np.sqrt(T), 1e-12)
    d1 = np.log(F / K) / sd + 0.5 * sd
    d2 = d1 - sd
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    return np.where(is_call, call, call - F + K)


def implied_vol(price, F, K, T, is_call, lo=0.01, hi=6.0):
    intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
    if not np.isfinite(price) or price <= intrinsic + 1e-9:
        return np.nan
    gap = lambda v: float(black(F, K, T, v, is_call)) - price
    if gap(lo) > 0 or gap(hi) < 0:
        return np.nan
    return brentq(gap, lo, hi, xtol=1e-8)


class ForwardCurve:
    """ETH forward in USDT: Binance spot times the carry implied by the Deribit futures curve."""

    def __init__(self, spot, times, forwards, index_price):
        order = np.argsort(times)
        self.spot = spot
        self.times = np.r_[0.0, np.asarray(times)[order]]
        self.log_carry = np.r_[0.0, np.log(np.asarray(forwards)[order] / index_price)]

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        tail = self.log_carry[-1] / self.times[-1] * t
        return self.spot * np.exp(np.where(t > self.times[-1], tail, np.interp(t, self.times, self.log_carry)))

    def carry_rate(self, t):
        return np.log(self(t) / self.spot) / t

    def with_spot(self, spot):
        clone = object.__new__(ForwardCurve)
        clone.spot, clone.times, clone.log_carry = spot, self.times, self.log_carry
        return clone

    def without_carry(self):
        clone = self.with_spot(self.spot)
        clone.log_carry = np.zeros_like(self.log_carry)
        return clone


@dataclass
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        d = k - self.m
        return self.a + self.b * (self.rho * d + np.sqrt(d * d + self.sigma ** 2))

    def dw(self, k):
        d = k - self.m
        return self.b * (self.rho + d / np.sqrt(d * d + self.sigma ** 2))

    def d2w(self, k):
        d = k - self.m
        return self.b * self.sigma ** 2 / (d * d + self.sigma ** 2) ** 1.5

    def density_g(self, k):
        w, w1, w2 = np.maximum(self.w(k), 1e-12), self.dw(k), self.d2w(k)
        return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2

    def min_variance(self):
        return self.a + self.b * self.sigma * np.sqrt(1 - self.rho ** 2)


def load_snapshot(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    return meta, pd.read_csv(folder / "options.csv"), pd.read_csv(folder / "futures.csv")


def build_forward_curve(meta, futures):
    fut = futures[futures.instrument_name != "ETH-PERPETUAL"].copy()
    fut["T"] = (fut.expiration_timestamp - meta["snapshot_ms"]) / 86_400_000 * DAY
    fut = fut[fut["T"] > 0.5 * DAY]
    return ForwardCurve(meta["binance_spot_usdt"], fut["T"].values, fut.mark_price.values,
                        meta["deribit_index_usd"])


def clean_quotes(meta, options, min_days=6, max_days=400, max_sd=3.0, max_spread=0.15):
    """Two-sided OTM implied vols per expiry; Deribit ETH premium x expiry forward = USD value."""
    q = options.copy()
    q["T"] = (q.expiration_timestamp - meta["snapshot_ms"]) / 86_400_000 * DAY
    q = q[q["T"].between(min_days * DAY, max_days * DAY)].copy()
    q["is_call"] = q.option_type.eq("call")
    q["F"] = q.groupby("expiration_timestamp").underlying_price.transform("median")
    q["k"] = np.log(q.strike / q.F)
    q = q[q.is_call == (q.k >= 0)].copy()

    def ivs(col):
        return [implied_vol(p * f, f, k, t, c) if p > 0 else np.nan
                for p, f, k, t, c in zip(q[col].fillna(0), q.F, q.strike, q["T"], q.is_call)]

    q["bid_iv"], q["ask_iv"], q["mark_iv_check"] = ivs("bid_price"), ivs("ask_price"), ivs("mark_price")
    q["mark_iv"] = q.mark_iv / 100
    q["mid_iv"] = (q.bid_iv + q.ask_iv) / 2
    q["spread_iv"] = q.ask_iv - q.bid_iv
    q = q[q.bid_iv.notna() & q.ask_iv.notna() & (q.spread_iv < max_spread)]
    q = q[np.abs(q.k) <= max_sd * q.mark_iv * np.sqrt(q["T"])]
    q["weight"] = 1 / np.maximum(q.spread_iv, 0.005)
    cols = ["instrument_name", "expiration_timestamp", "T", "F", "strike", "k", "is_call", "bid_iv",
            "ask_iv", "mid_iv", "mark_iv", "mark_iv_check", "spread_iv", "weight", "open_interest"]
    return q[cols].sort_values(["T", "k"]).reset_index(drop=True)


def fit_svi(k, iv, T, weight):
    weight = weight / weight.mean()
    w_mkt = iv ** 2 * T
    atm_w = float(np.interp(0.0, k, w_mkt))
    k_check = np.linspace(-2.5, 2.5, 101)

    def residuals(p):
        s = SVI(*p)
        fit = weight * (np.sqrt(np.maximum(s.w(k), 1e-10) / T) - iv)
        butterfly = 5 * np.minimum(s.density_g(k_check), 0)
        floor = 50 * min(s.min_variance(), 0) / max(atm_w, 1e-6)
        lee = 5 * max(s.b * (1 + abs(s.rho)) - 2, 0)
        return np.r_[fit, butterfly, floor, lee]

    lower = np.array([-2 * w_mkt.max(), 1e-4, -0.99, -1.0, 1e-3])
    upper = np.array([2 * w_mkt.max(), 2.0, 0.99, 1.0, 2.0])
    best = None
    for rho0 in (-0.4, 0.0, 0.3):
        for m0 in (-0.1, 0.0, 0.1):
            for sig0 in (0.05, 0.2, 0.5):
                b0 = max(atm_w / (2 * sig0), 0.01)
                x0 = np.clip([atm_w - b0 * sig0, b0, rho0, m0, sig0], lower + 1e-9, upper - 1e-9)
                res = least_squares(residuals, x0, bounds=(lower, upper), max_nfev=4000)
                if best is None or res.cost < best.cost:
                    best = res
    svi = SVI(*best.x)
    rmse = float(np.sqrt(np.mean((np.sqrt(np.maximum(svi.w(k), 1e-10) / T) - iv) ** 2)))
    return svi, rmse


class VolSurface:
    """Total implied variance w(T, k), k = ln(K / F_T): SVI per expiry, PCHIP across expiries."""

    def __init__(self, T_nodes, W_nodes, k_grid, forward, slices=None):
        self.T_nodes = np.asarray(T_nodes, dtype=float)
        self.k_grid = np.asarray(k_grid, dtype=float)
        self.forward = forward
        self.slices = slices or []
        W = np.maximum(np.asarray(W_nodes, dtype=float), 1e-8)
        self.calendar_repairs = int((np.diff(W, axis=0) < 0).sum())
        self.W_nodes = np.maximum.accumulate(W, axis=0)
        values = np.vstack([np.zeros_like(self.k_grid), self.W_nodes])
        self._w = PchipInterpolator(np.r_[0.0, self.T_nodes], values, axis=0, extrapolate=False)
        self._w_T = self._w.derivative()

    @classmethod
    def from_quotes(cls, quotes, forward, k_grid=None):
        k_grid = np.linspace(-3.0, 3.0, 601) if k_grid is None else k_grid
        T_nodes, W_nodes, slices = [], [], []
        for expiry, grp in quotes.groupby("expiration_timestamp"):
            if len(grp) < 6:
                continue
            T = grp["T"].iloc[0]
            svi, rmse = fit_svi(grp.k.values, grp.mid_iv.values, T, grp.weight.values)
            T_nodes.append(T)
            W_nodes.append(svi.w(k_grid))
            slices.append({"expiry": pd.to_datetime(expiry, unit="ms").strftime("%d%b%y").upper(),
                           "T": T, "F": grp.F.iloc[0], "svi": svi, "rmse": rmse, "n_quotes": len(grp),
                           "min_g": float(svi.density_g(k_grid).min())})
        return cls(T_nodes, W_nodes, k_grid, forward, slices)

    def w_rows(self, T):
        T = np.atleast_1d(np.asarray(T, dtype=float))
        T_last = self.T_nodes[-1]
        rows, slope = self._w(np.minimum(T, T_last)), self._w_T(np.minimum(T, T_last))
        beyond = T > T_last
        if beyond.any():
            rows[beyond] = np.outer(T[beyond] / T_last, self.W_nodes[-1])
            slope[beyond] = self.W_nodes[-1] / T_last
        return rows, slope

    def implied_vol(self, T, k):
        return np.sqrt(np.interp(k, self.k_grid, self.w_rows(T)[0][0]) / T)

    def implied_vol_strike(self, T, K):
        return self.implied_vol(T, np.log(K / self.forward(T)))

    def atm_vol(self, T):
        return float(self.implied_vol(T, 0.0))

    def local_vol(self, t, floor=0.10, cap=4.0):
        """Dupire local vol in implied-variance form (Gatheral) on (t, k_grid)."""
        w, w_T = self.w_rows(t)
        w = np.maximum(w, 1e-10)
        dk = self.k_grid[1] - self.k_grid[0]
        w_k = np.gradient(w, dk, axis=1)
        w_kk = np.gradient(w_k, dk, axis=1)
        k = self.k_grid[None, :]
        denom = 1 - k / w * w_k + 0.25 * (-0.25 - 1 / w + k ** 2 / w ** 2) * w_k ** 2 + 0.5 * w_kk
        return np.clip(np.sqrt(np.maximum(w_T, 0) / np.maximum(denom, 1e-3)), floor, cap)

    def bumped(self, vol_shift=0.0, skew_shift=0.0, k_shift=0.0):
        """Scenario surface: parallel vol shift, skew tilt per sd of moneyness, sticky-strike shift."""
        iv = np.sqrt(self.W_nodes / self.T_nodes[:, None])
        if k_shift:
            iv = np.array([np.interp(self.k_grid + k_shift, self.k_grid, row) for row in iv])
        atm = np.array([np.interp(0.0, self.k_grid, row) for row in iv])
        z = np.clip(self.k_grid[None, :] / (atm[:, None] * np.sqrt(self.T_nodes[:, None])), -3, 3)
        iv = np.maximum(iv + vol_shift + skew_shift * z, 0.05)
        return VolSurface(self.T_nodes, iv ** 2 * self.T_nodes[:, None], self.k_grid, self.forward)

    def slice_table(self):
        rows = []
        for s in self.slices:
            a, b, rho, m, sig = astuple(s["svi"])
            rows.append({"expiry": s["expiry"], "days": round(s["T"] * 365, 1), "forward": s["F"],
                         "atm_vol": self.atm_vol(s["T"]), "a": a, "b": b, "rho": rho, "m": m, "sigma": sig,
                         "fit_rmse_vol": s["rmse"], "n_quotes": s["n_quotes"], "min_density_g": s["min_g"]})
        return pd.DataFrame(rows)
