"""Merton jump-diffusion extension: calibration, accumulator pricing and dealer hedging risk,
compared against the local vol framework on the same snapshot, curves and term sheet."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.special import gammaln
from scipy.stats import norm

from accumulator import AccumulatorTerms, LocalVolMC, accumulator_cashflows
from pde import LocalVolPDE
from rates import OISCurve
from vol_surface import DAY, VolSurface, black, build_forward_curve, clean_quotes, implied_vol, load_snapshot

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "data").exists() else HERE.parent
SNAPSHOT = ROOT / "data" / "20261210_0755"
OUT = ROOT / "output" / SNAPSHOT.name
AUTHOR = "D. Allen"
N = np.arange(41)[:, None]
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


class Merton:
    """Merton jump-diffusion on X_t = S_t / F(0,t): piecewise-constant diffusion vol between expiries,
    global jump intensity and lognormal jump sizes, with the martingale compensator lam * k."""

    def __init__(self, nodes, sigmas, lam, mu_j, sig_j):
        self.nodes, self.sigmas = np.asarray(nodes, dtype=float), np.asarray(sigmas, dtype=float)
        self.lam, self.mu_j, self.sig_j = lam, mu_j, sig_j
        self.k = np.exp(mu_j + 0.5 * sig_j ** 2) - 1
        steps = np.diff(np.r_[0.0, self.nodes])
        self.node_var = np.r_[0.0, np.cumsum(self.sigmas ** 2 * steps)]

    def diffusion_var(self, T):
        T = np.asarray(T, dtype=float)
        tail = self.node_var[-1] + self.sigmas[-1] ** 2 * (T - self.nodes[-1])
        return np.where(T > self.nodes[-1], tail, np.interp(T, np.r_[0.0, self.nodes], self.node_var))

    def series(self, F, T):
        lt = self.lam * T
        p = np.exp(-lt + N * np.log(lt) - gammaln(N + 1))
        F_n = F * np.exp(-self.lam * self.k * T) * (1 + self.k) ** N
        sig_n = np.sqrt((self.diffusion_var(T) + N * self.sig_j ** 2) / T)
        return p, F_n, sig_n

    def price(self, F, K, T, is_call):
        p, F_n, sig_n = self.series(F, T)
        return np.sum(p * black(F_n, K, T, sig_n, is_call), axis=0)

    def martingale_error(self, F, T):
        p, F_n, _ = self.series(F, T)
        return float(np.max(np.abs(np.sum(p * F_n, axis=0) / F - 1)))

    def implied_vols(self, F, K, T, is_call):
        prices = self.price(F, K, T, is_call)
        return np.array([implied_vol(*args) for args in zip(prices, F, K, T, is_call)])

    def params(self):
        out = {f"sigma_to_{round(t * 365)}d": s for t, s in zip(self.nodes, self.sigmas)}
        return {**out, "lambda": self.lam, "mu_j": self.mu_j, "sig_j": self.sig_j, "k": self.k,
                "jumps_per_3m": self.lam * 0.25}


def calibrate_merton(quotes):
    F, K, T, c = quotes.F.values, quotes.strike.values, quotes["T"].values, quotes.is_call.values
    iv = quotes.mid_iv.values
    sd = iv * np.sqrt(T)
    mid = black(F, K, T, iv, c)
    vega = F * norm.pdf(np.log(F / K) / sd + 0.5 * sd) * np.sqrt(T)
    m = K / F
    w = quotes.weight.values / quotes.weight.mean() * np.where((m >= 0.8) & (m <= 1.15), 2.0, 1.0)
    nodes = np.sort(quotes["T"].unique())
    n = nodes.size
    atm = np.array([np.interp(0.0, *quotes[quotes["T"] == t][["k", "mid_iv"]].values.T) for t in nodes])

    build = lambda p: Merton(nodes, p[:n], *p[n:])
    residuals = lambda p: w * (build(p).price(F, K, T, c) - mid) / vega
    lower = [0.05] * n + [0.1, -0.6, 0.02]
    upper = [1.5] * n + [30.0, 0.3, 0.8]
    best = None
    for l0 in (1.0, 5.0, 15.0):
        for m0 in (-0.15, -0.05, 0.05):
            for j0 in (0.1, 0.3):
                x0 = np.r_[0.85 * atm, l0, m0, j0]
                res = least_squares(residuals, x0, bounds=(lower, upper), max_nfev=4000)
                if best is None or res.cost < best.cost:
                    best = res
    return build(best.x)


def fit_table(model, surface, quotes):
    q = quotes.copy()
    q["mjd_iv"] = model.implied_vols(q.F.values, q.strike.values, q["T"].values, q.is_call.values)
    q["svi_iv"] = [float(surface.implied_vol(t, k)) for t, k in zip(q["T"], q.k)]
    q["core"] = (q.strike / q.F).between(0.8, 1.15)
    rmse = lambda a, b: float(np.sqrt(np.nanmean((a - b) ** 2)) * 100)
    rows = []
    for (expiry, T), g in q.groupby(["expiration_timestamp", "T"]):
        c = g[g.core]
        rows.append({"expiry": pd.to_datetime(expiry, unit="ms").strftime("%d%b%y").upper(), "days": round(T * 365),
                     "quotes": len(g), "mjd_rmse_vols": rmse(g.mjd_iv, g.mid_iv), "svi_rmse_vols": rmse(g.svi_iv, g.mid_iv),
                     "mjd_core_rmse_vols": rmse(c.mjd_iv, c.mid_iv), "svi_core_rmse_vols": rmse(c.svi_iv, c.mid_iv),
                     "martingale_error": model.martingale_error(g.F.values[:1], np.array([T]))})
    return pd.DataFrame(rows), q


def no_ko_fp(put, terms, forward, discount):
    times = terms.fixing_times
    F, df = forward(times), discount(times)

    def strip(kp):
        K = kp * terms.spot
        return float(np.sum(df * terms.shares_per_week * ((F - K) - (terms.gearing - 1) * put(F, K, times))))

    return brentq(strip, 0.3, 1.5)


class MertonMC(LocalVolMC):
    """Exact daily simulation of the Merton process with antithetic diffusion and jump-size normals."""

    def __init__(self, model, forward, terms, discount, n_paths=100_000, seed=7):
        self.forward, self.terms = forward, terms
        rng = np.random.default_rng(seed)
        days, half = int(terms.fixing_days[-1]), n_paths // 2
        day_var = np.diff(model.diffusion_var(np.arange(days + 1) * DAY))
        x = np.zeros(2 * half)
        self.daily = np.empty((2 * half, days + 1))
        self.daily[:, 0] = forward.spot
        for d in range(1, days + 1):
            z, e = rng.standard_normal(half), rng.standard_normal(half)
            n = rng.poisson(model.lam * DAY, half)
            drift = -0.5 * day_var[d - 1] - model.lam * model.k * DAY
            diff = np.sqrt(day_var[d - 1]) * z
            spread = np.sqrt(n) * model.sig_j * e
            x += drift + np.concatenate([diff + n * model.mu_j + spread, -diff + n * model.mu_j - spread])
            self.daily[:, d] = forward(d * DAY) * np.exp(x)
        self.fixings = self.daily[:, terms.fixing_days]
        self.df = discount(terms.fixing_times)


def ko_overshoot(mc, terms):
    _, _, first_ko = accumulator_cashflows(mc.fixings, terms, terms.strike)
    hit = np.where(first_ko < terms.n_periods)[0]
    return mc.fixings[hit, first_ko[hit]] / terms.spot - terms.ko_level


def daily_value_tables(pde, fp):
    """Post-fixing local vol values U[d, x, state] for every day, from one PDE roll-back."""
    t = pde.terms
    df = pde.discount(t.fixing_times)
    jump = pde._accumulator_jump(fp, lambda week, S, shares, k: df[week - 1] * shares * (S - k))
    spd = pde.steps_per_day
    week_at = {int(d) * spd: w for w, d in enumerate(t.fixing_days, start=1)}
    days = int(t.fixing_days[-1])
    tables = np.zeros((days + 1, pde.x.size, 2))
    U = jump(t.n_periods, np.zeros((pde.x.size, 2)))
    damp = pde.rannacher
    for s in range(pde.n_steps - 1, -1, -1):
        U = pde._step(s, U, 1.0 if damp > 0 else 0.5)
        damp -= 1
        if s % spd == 0:
            tables[s // spd] = U
        if s in week_at and s > 0:
            U = jump(week_at[s], U)
            damp = pde.rannacher
    return tables


def dealer_pnl(daily, forward, terms, discount, tables, x_grid, fp):
    """Dealer sells at fp and delta hedges once a day with ETH futures using local vol deltas.
    Everything is discounted to today; futures gains are the martingale increments of X."""
    days = daily.shape[1] - 1
    X = daily / forward(np.arange(days + 1) * DAY)[None, :]
    x = np.log(X)
    U_x = np.gradient(tables, x_grid[1] - x_grid[0], axis=1)
    _, cash, first_ko = accumulator_cashflows(daily[:, terms.fixing_days], terms, fp)
    payoff = cash @ discount(terms.fixing_times)
    hedge = np.zeros(daily.shape[0])
    for d in range(days):
        n_fixed = d // terms.period_days
        knocked = first_ko < n_fixed
        guaranteed = knocked & (first_ko < terms.guaranteed_periods) & (n_fixed < terms.guaranteed_periods)
        ux = np.where(knocked, 0.0, np.interp(x[:, d], x_grid, U_x[d, :, 0]))
        ux = np.where(guaranteed, np.interp(x[:, d], x_grid, U_x[d, :, 1]), ux)
        hedge += ux * (X[:, d + 1] / X[:, d] - 1)
    return hedge - payoff


def tail_stats(pnl, bp_value):
    q95, q99 = np.quantile(pnl, [0.05, 0.01])
    stats = {"mean": pnl.mean(), "std": pnl.std(), "VaR95": q95, "ES95": pnl[pnl <= q95].mean(),
             "VaR99": q99, "ES99": pnl[pnl <= q99].mean()}
    return stats, {k: v / bp_value for k, v in stats.items()}


def plot(model, surface, fit_quotes, over_lv, over_mjd, pnl_lv, pnl_mjd):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    for a, days in zip(ax[0], (15, 106)):
        g = fit_quotes[np.isclose(fit_quotes["T"] * 365, days, atol=0.5)]
        T, F = g["T"].iloc[0], g.F.iloc[0]
        kk = np.linspace(g.k.min() - 0.05, g.k.max() + 0.05, 120)
        K = F * np.exp(kk)
        mjd = model.implied_vols(np.full_like(K, F), K, np.full_like(K, T), K >= F)
        a.errorbar(np.exp(g.k), g.mid_iv * 100, yerr=[(g.mid_iv - g.bid_iv) * 100, (g.ask_iv - g.mid_iv) * 100],
                   fmt="o", ms=3, color="grey", alpha=0.7, label="Deribit bid / ask")
        a.plot(np.exp(kk), surface.implied_vol(T, kk) * 100, lw=1.6, label="SVI (local vol input)")
        a.plot(np.exp(kk), mjd * 100, lw=1.6, ls="--", label="Merton jump-diffusion")
        a.set(title=f"{days}d smile", xlabel="K / F", ylabel="implied vol %")
        a.legend()

    bins = np.linspace(0, max(np.quantile(over_lv, 0.995), np.quantile(over_mjd, 0.995)) * 100, 60)
    ax[1, 0].hist(over_lv * 100, bins=bins, density=True, alpha=0.6, label=f"local vol, mean {over_lv.mean():.2%}")
    ax[1, 0].hist(over_mjd * 100, bins=bins, density=True, alpha=0.6, label=f"Merton, mean {over_mjd.mean():.2%}")
    ax[1, 0].set(title="KO overshoot at the knock-out fixing", xlabel="S_KO / S0 - 110%  (%)", ylabel="density")
    ax[1, 0].legend()

    lo = min(np.quantile(pnl_lv, 0.002), np.quantile(pnl_mjd, 0.002))
    hi = max(np.quantile(pnl_lv, 0.998), np.quantile(pnl_mjd, 0.998))
    bins = np.linspace(lo, hi, 90)
    ax[1, 1].hist(pnl_lv, bins=bins, density=True, alpha=0.6, label="local vol paths")
    ax[1, 1].hist(pnl_mjd, bins=bins, density=True, alpha=0.6, label="Merton paths")
    for pnl, c in ((pnl_lv, "tab:blue"), (pnl_mjd, "tab:orange")):
        ax[1, 1].axvline(np.quantile(pnl, 0.01), color=c, ls="--", lw=1)
    ax[1, 1].axvline(0, color="black", lw=0.8)
    ax[1, 1].set(title="Dealer P&L, daily local vol delta hedge (dashed = 1% VaR)", xlabel="USDT (91 ETH base)",
                 ylabel="density")
    ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig09_jump_model_risk.png", metadata={"Author": AUTHOR})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, options, futures = load_snapshot(SNAPSHOT)
    forward = build_forward_curve(meta, futures)
    quotes = clean_quotes(meta, options)
    surface = VolSurface.from_quotes(quotes, forward)
    ois = OISCurve.from_csv(ROOT / "data" / "sofr_ois.csv", meta["snapshot_utc"][:10])

    pde = LocalVolPDE(surface, forward, AccumulatorTerms(spot=forward.spot), ois)
    fp_lv = pde.zero_cost_strike()
    terms = AccumulatorTerms(spot=forward.spot, strike=fp_lv)
    pde.terms = terms

    short = quotes[quotes["T"] <= 110 / 365].reset_index(drop=True)
    model = calibrate_merton(short)
    fit, fit_quotes = fit_table(model, surface, short)
    assert fit.martingale_error.max() < 1e-10

    lv_put = lambda F, K, T: black(F, K, T, np.array([float(surface.implied_vol_strike(t, K)) for t in T]), False)
    mjd_put = lambda F, K, T: model.price(F, K, T, False)
    noko_lv, noko_mjd = no_ko_fp(lv_put, terms, forward, ois), no_ko_fp(mjd_put, terms, forward, ois)

    lv_mc = LocalVolMC(surface, forward, terms, ois)
    mjd_mc = MertonMC(model, forward, terms, ois)
    fp_lv_mc, fp_mjd = lv_mc.zero_cost_strike(), mjd_mc.zero_cost_strike()
    mjd_mc.terms = AccumulatorTerms(spot=forward.spot, ko_level=100.0)
    noko_mjd_mc = mjd_mc.zero_cost_strike(0.3, 1.5)
    mjd_mc.terms = terms
    st_lv, st_mjd = lv_mc.stats(fp_lv), mjd_mc.stats(fp_lv)
    over_lv, over_mjd = ko_overshoot(lv_mc, terms), ko_overshoot(mjd_mc, terms)

    tables = daily_value_tables(pde, fp_lv)
    U_x0 = np.gradient(tables[0, :, 0], pde.x[1] - pde.x[0])
    pv0 = float(np.interp(0.0, pde.x, tables[0, :, 0]))
    delta0 = float(np.interp(0.0, pde.x, U_x0)) / forward.spot
    pnl_lv = dealer_pnl(lv_mc.daily, forward, terms, ois, tables, pde.x, fp_lv)
    pnl_mjd = dealer_pnl(mjd_mc.daily, forward, terms, ois, tables, pde.x, fp_lv)

    bp_value = abs(mjd_mc.value(fp_lv + 0.005) - mjd_mc.value(fp_lv - 0.005)) / 0.01 * 1e-4
    usd_lv, bp_lv = tail_stats(pnl_lv, bp_value)
    usd_mjd, bp_mjd = tail_stats(pnl_mjd, bp_value)
    model_reserve_bp = max(0.0, -bp_mjd["mean"])
    tail_charge_bp = 0.10 * terms.maturity * max(0.0, bp_lv["ES99"] - bp_mjd["ES99"])

    params = pd.DataFrame([{**model.params(), "calibration_quotes": len(short),
                            "expiries": ", ".join(fit.expiry), "max_martingale_error": fit.martingale_error.max()}])
    pricing = pd.DataFrame([
        ("No-KO zero-cost FP, closed form", noko_lv, noko_mjd),
        ("No-KO zero-cost FP, Merton MC", np.nan, noko_mjd_mc),
        ("Zero-cost FP, PDE", fp_lv, np.nan),
        ("Zero-cost FP, MC", fp_lv_mc, fp_mjd),
        ("MC std error on FP", lv_mc.strike_error(fp_lv_mc), mjd_mc.strike_error(fp_mjd)),
        ("Investor PV at local vol FP (USDT)", lv_mc.value(fp_lv), mjd_mc.value(fp_lv)),
        ("Expected ETH accumulated", st_lv["expected_shares"], st_mjd["expected_shares"]),
        ("Probability of KO", st_lv["prob_ko"], st_mjd["prob_ko"]),
        ("KO overshoot mean", over_lv.mean(), over_mjd.mean()),
        ("KO overshoot median", np.median(over_lv), np.median(over_mjd)),
        ("KO overshoot 95th percentile", np.quantile(over_lv, 0.95), np.quantile(over_mjd, 0.95)),
    ], columns=["metric", "local_vol", "merton"])
    pricing["merton_minus_local_vol"] = pricing.merton - pricing.local_vol
    hedge = pd.DataFrame({"statistic": list(usd_lv), "local_vol_usdt": list(usd_lv.values()),
                          "merton_usdt": list(usd_mjd.values()), "local_vol_fp_bp": list(bp_lv.values()),
                          "merton_fp_bp": list(bp_mjd.values())})
    reserve = pd.DataFrame([
        ("Dealer sells at local vol zero-cost FP", fp_lv),
        ("Merton zero-cost FP", fp_mjd),
        ("Value of 1bp of FP (USDT)", bp_value),
        ("Model reserve: expected dealer loss on Merton paths (bp of FP)", model_reserve_bp),
        ("Capital charge: 10% p.a. on incremental 99% ES for 91 days (bp of FP)", tail_charge_bp),
        ("Indicative jump reserve (bp of FP)", model_reserve_bp + tail_charge_bp),
        ("FP quoted after jump reserve (raised against the client)", fp_lv + (model_reserve_bp + tail_charge_bp) * 1e-4),
        ("Check: local vol PDE day-0 PV from hedge tables (USDT)", pv0),
        ("Local vol model delta at day 0, fixed local vol surface (ETH)", delta0),
    ], columns=["item", "value"])

    pd.set_option("display.width", 200)
    for title, df in [("Merton parameters", params), ("smile fit by expiry", fit), ("pricing comparison", pricing),
                      ("dealer daily delta-hedge P&L", hedge), ("jump reserve", reserve)]:
        print(f"\n{title}\n" + df.round(6).to_string(index=False))

    plot(model, surface, fit_quotes, over_lv, over_mjd, pnl_lv, pnl_mjd)
    with pd.ExcelWriter(OUT / "jump_model_risk.xlsx", engine="openpyxl") as xl:
        for name, df in [("merton_parameters", params), ("smile_fit", fit), ("pricing_comparison", pricing),
                         ("hedge_pnl", hedge), ("jump_reserve", reserve)]:
            df.to_excel(xl, sheet_name=name, index=False)
        xl.book.properties.creator = AUTHOR
    print(f"\nresults written to {OUT}")


if __name__ == "__main__":
    main()
