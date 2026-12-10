"""Price the Project 3 ETH accumulator off a Deribit snapshot and write figures and Excel.

Author: D. Allen
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from accumulator import AccumulatorTerms
from analysis import DualEngine, realized_vs_implied
from fetch_market_data import latest_snapshot, take_snapshot
from rates import OISCurve
from vol_surface import VolSurface, build_forward_curve, clean_quotes, load_snapshot

AUTHOR = "D. Allen"
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, metadata={"Author": AUTHOR})
    plt.close(fig)


def plot_smiles(surface, quotes, out):
    cols, n = 4, len(surface.slices)
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(14, 3.2 * np.ceil(n / cols)), squeeze=False)
    for ax, s in zip(axes.flat, surface.slices):
        q = quotes[np.isclose(quotes["T"], s["T"])]
        kk = np.linspace(q.k.min() - 0.15, q.k.max() + 0.15, 200)
        ax.errorbar(np.exp(q.k), q.mid_iv * 100, yerr=[(q.mid_iv - q.bid_iv) * 100, (q.ask_iv - q.mid_iv) * 100],
                    fmt="o", ms=3, color="grey", alpha=0.7, label="bid / ask")
        ax.plot(np.exp(kk), np.sqrt(s["svi"].w(kk) / s["T"]) * 100, lw=1.6, label="SVI")
        ax.set(title=f'{s["expiry"]} ({s["T"] * 365:.0f}d)  rmse {s["rmse"] * 100:.2f} vols',
               xlabel="K / F", ylabel="implied vol %")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes[0, 0].legend()
    save(fig, out, "fig01_svi_smiles.png")


def plot_surfaces(surface, forward, out, horizon):
    m = np.linspace(0.6, 1.4, 81)
    T = np.linspace(7, 270, 60) / 365
    iv = np.array([surface.implied_vol(t, np.log(m)) for t in T]) * 100
    t_lv, m_lv = np.linspace(2, horizon, 60) / 365, np.linspace(0.6, 1.3, 71)
    lv = np.array([np.interp(np.log(m_lv), surface.k_grid, row) for row in surface.local_vol(t_lv)]) * 100

    fig = plt.figure(figsize=(13, 5))
    for i, (xs, ts, z, cmap, zl, title) in enumerate([
            (m, T, iv, "viridis", "implied vol %", "ETH implied vol surface (SVI)"),
            (m_lv, t_lv, np.minimum(lv, 250), "magma", "local vol %", "Dupire local vol over the accumulator life")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        X, Y = np.meshgrid(xs * 100, ts * 365)
        ax.plot_surface(X, Y, z, cmap=cmap, linewidth=0)
        ax.set(xlabel="K/F %" if i == 0 else "S/F %", ylabel="days", zlabel=zl, title=title)
        ax.view_init(25, -60)
    save(fig, out, "fig02_iv_and_local_vol_surface.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    days = np.arange(7, 271)
    for k, c in [(0.8, "tab:red"), (0.9, "tab:orange"), (1.0, "black"), (1.1, "tab:green")]:
        ax[0].plot(days, [float(surface.implied_vol_strike(d / 365, k * forward.spot)) * 100 for d in days],
                   color=c, label=f"K = {k:.0%} spot")
    for s in surface.slices:
        ax[0].axvline(s["T"] * 365, color="grey", lw=0.5, ls=":")
    ax[0].axvline(horizon, color="tab:blue", ls="--", lw=1, label="accumulator maturity")
    ax[0].set(xlabel="days", ylabel="implied vol %", title="Term structure by strike")
    ax[0].legend()
    for d, c in [(7, "tab:red"), (21, "tab:orange"), (49, "tab:green"), (91, "tab:blue")]:
        row = surface.local_vol(d / 365)[0]
        ax[1].plot(m_lv * 100, np.interp(np.log(m_lv), surface.k_grid, row) * 100, color=c, label=f"local vol {d}d")
        ax[1].plot(m_lv * 100, surface.implied_vol(d / 365, np.log(m_lv)) * 100, color=c, ls="--", lw=0.8)
    ax[1].set(ylim=(40, 200), xlabel="S/F %   (dashed = implied vol)", ylabel="vol %",
              title="Local vol vs implied vol")
    ax[1].legend()
    save(fig, out, "fig03_term_structure_and_lv_slices.png")


def plot_realized(hist, out):
    h = hist.dropna(subset=["rv_30d"]).tail(365)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(h.date, h.rv_30d * 100, lw=1, label="30d realized")
    ax.plot(h.date, h.rv_90d * 100, lw=1, label="90d realized")
    ax.plot(h.date, h.dvol * 100, lw=1.4, color="black", label="Deribit DVOL (30d implied)")
    ax.set(ylabel="vol %", title="ETH implied vs realized volatility, last 12 months")
    ax.legend()
    save(fig, out, "fig04_implied_vs_realized.png")


def plot_pricing(engine, curve, stats, out):
    t = engine.terms
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(curve.fp * 100, curve.pv_pde, label="local vol PDE")
    ax[0].plot(curve.fp * 100, curve.pv_mc, "o", ms=3, label="local vol MC")
    ax[0].axhline(0, color="black", lw=0.8)
    ax[0].axvline(engine.fp * 100, color="tab:red", lw=0.8, ls=":")
    ax[0].set(xlabel="forward price, % of initial spot", ylabel="investor PV, USDT (91 ETH base)",
              title=f"Zero-cost FP = {engine.fp:.2%} (PDE), {engine.fp_mc:.2%} (MC)")
    ax[0].legend()

    weeks = np.arange(1, t.n_periods + 1)
    ax[1].bar(weeks, stats["ko_by_week"] * 100, alpha=0.7, label="KO in week")
    ax[1].plot(weeks, np.cumsum(stats["ko_by_week"]) * 100, color="black", marker="o", ms=3, label="cumulative")
    ax[1].axvspan(0.5, t.guaranteed_periods + 0.5, color="tab:orange", alpha=0.15, label="guaranteed period")
    ax[1].set(xlabel="week", ylabel="%", title=f'P(KO) {stats["prob_ko"]:.1%}, E[life] {stats["expected_life_weeks"]:.1f} weeks')
    ax[1].legend()

    w = t.shares_per_week
    bins = np.arange(2.5 * w, t.max_shares + w, w)
    weights = np.ones_like(stats["shares"]) / stats["shares"].size * 100
    ax[2].hist(stats["shares"], bins=bins, weights=weights, color="tab:green", alpha=0.75, edgecolor="white")
    ax[2].set_xlim(0, t.max_shares + 4)
    ax[2].set_xticks([0, 21, 49, 91, 140, 182])
    ax[2].set(xlabel="ETH accumulated per contract (max 182)", ylabel="probability %",
              title=f'Shares: mean {stats["expected_shares"]:.1f}, max {t.max_shares:.0f} ETH')
    save(fig, out, "fig05_pricing_and_ko_profile.png")


def plot_ladder(ladder, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    x = ladder.spot_shock * 100
    ax[0].plot(x, ladder.pv_pde_sticky_moneyness, label="PDE, sticky moneyness")
    ax[0].plot(x, ladder.pv_pde_sticky_strike, ls="--", label="PDE, sticky strike")
    ax[0].plot(x, ladder.pv_mc_sticky_moneyness, "o", ms=4, label="MC, sticky moneyness")
    ax[0].axhline(0, color="black", lw=0.8)
    ax[0].set(xlabel="instant spot shock %", ylabel="investor PV, USDT", title="Day-1 MTM ladder (dealer = minus investor)")
    ax[0].legend()
    ax[1].plot(x, ladder.delta_pde_eth, label="PDE")
    ax[1].plot(x, ladder.delta_mc_eth, "o", ms=4, label="MC")
    ax[1].set(xlabel="instant spot shock %", ylabel="ETH", title="Investor delta = ETH the dealer buys to hedge")
    ax[1].legend()
    save(fig, out, "fig06_spot_ladder.png")


def plot_payoff(stats, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(stats["pv"], bins=120, color="tab:grey", alpha=0.8, density=True)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="investor PV per path, USDT (91 ETH base)", title="Path-wise payoff distribution at the zero-cost FP (MC)")
    save(fig, out, "fig07_payoff_distribution.png")


def plot_convergence(engine, mc_conv, pde_conv, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].fill_between(mc_conv.paths, mc_conv.fp_min * 100, mc_conv.fp_max * 100, alpha=0.25, label="MC range, 3 seeds")
    ax[0].plot(mc_conv.paths, mc_conv.fp_mean * 100, marker="o", label="MC mean")
    ax[0].axhline(engine.fp * 100, color="tab:red", ls="--", label="PDE")
    ax[0].set(xscale="log", xlabel="paths", ylabel="zero-cost FP %", title="Monte Carlo convergence")
    ax[0].legend()
    labels = [f"{r.n_x} x {r.steps_per_day}/day" for r in pde_conv.itertuples()]
    ax[1].plot(labels, pde_conv.fp * 100, marker="o")
    ax[1].set(xlabel="space nodes x time steps", ylabel="zero-cost FP %", title="PDE grid convergence")
    save(fig, out, "fig08_engine_convergence.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="pull a fresh market snapshot first")
    parser.add_argument("--snapshot", default=None)
    parser.add_argument("--ois", default=str(HERE / "data" / "sofr_ois.csv"))
    parser.add_argument("--paths", type=int, default=100_000)
    parser.add_argument("--quick", action="store_true", help="skip the convergence studies")
    args = parser.parse_args()

    folder = take_snapshot() if args.fetch else Path(args.snapshot or latest_snapshot())
    meta, options, futures = load_snapshot(folder)
    out = HERE / "output" / folder.name
    out.mkdir(parents=True, exist_ok=True)

    forward = build_forward_curve(meta, futures)
    quotes = clean_quotes(meta, options)
    surface = VolSurface.from_quotes(quotes, forward)
    ois = OISCurve.from_csv(args.ois, meta["snapshot_utc"][:10])
    terms = AccumulatorTerms(spot=forward.spot)
    engine = DualEngine(surface, forward, terms, ois, n_paths=args.paths)
    t = engine.terms
    T = t.maturity

    crossref, greeks = engine.crossref()
    check = engine.no_ko_check()
    vanilla = engine.vanilla_check()
    sheet = engine.termsheet_sensitivity()
    market = engine.market_scenarios()
    ladder = engine.spot_ladder()
    curve = engine.value_curve()
    stats = engine.mc.stats(engine.fp)
    mc_conv = None if args.quick else engine.mc_convergence()
    pde_conv = None if args.quick else engine.pde_convergence()
    hist = realized_vs_implied(pd.read_csv(folder / "eth_daily.csv"), pd.read_csv(folder / "dvol.csv"))

    fixings = pd.DataFrame({"week": np.arange(1, t.n_periods + 1), "day": t.fixing_days,
                            "date": [pd.Timestamp(meta["snapshot_utc"][:10]) + pd.Timedelta(days=int(d)) for d in t.fixing_days],
                            "forward_usdt": forward(t.fixing_times), "ois_zero_rate": ois.zero_rate(t.fixing_times),
                            "discount_factor": ois(t.fixing_times),
                            "atm_vol": [surface.atm_vol(x) for x in t.fixing_times]})
    ko_profile = pd.DataFrame({"week": fixings.week, "ko_probability": stats["ko_by_week"],
                               "cumulative": np.cumsum(stats["ko_by_week"])})

    summary = pd.DataFrame([
        ("Author", AUTHOR),
        ("Snapshot (UTC)", meta["snapshot_utc"]),
        ("Initial spot, Binance ETHUSDT mid", round(forward.spot, 2)),
        ("Deribit ETH index (USD)", meta["deribit_index_usd"]),
        ("Schedule", "13 weeks (91d), 1 ETH/day (7 ETH/wk base, 14 ETH/wk geared, 6 ETH on wks 4-13 KO, 21 ETH 3w guarantee)"),
        ("Base notional (91 ETH, USDT)", round(t.notional, 2)),
        ("Max accumulation (ETH)", t.max_shares),
        ("Drift", "Deribit ETH futures curve"),
        ("3M forward (USDT)", round(float(forward(T)), 2)),
        ("3M forward-implied carry (p.a.)", round(float(forward.carry_rate(T)), 6)),
        ("Discounting", ois.label),
        ("3M SOFR OIS par rate", float(ois.points.rate.iloc[-1])),
        ("Discount factor at maturity", round(float(ois(T)), 6)),
        ("3M ATM implied vol", round(surface.atm_vol(T), 4)),
        ("3M implied vol at FP strike", round(float(surface.implied_vol_strike(T, engine.fp * forward.spot)), 4)),
        ("Zero-cost FP, PDE (% of spot)", round(engine.fp, 6)),
        ("Zero-cost FP, PDE (USDT)", round(engine.fp * forward.spot, 2)),
        ("Zero-cost FP, MC (% of spot)", round(engine.fp_mc, 6)),
        ("MC std error on FP", round(engine.mc.strike_error(engine.fp_mc), 6)),
        ("PDE - MC (bp of spot)", round((engine.fp - engine.fp_mc) * 1e4, 2)),
        ("KO level (USDT)", round(t.ko_level * forward.spot, 2)),
        ("Probability of KO (PDE)", round(crossref.pde.iloc[3], 4)),
        ("Expected ETH accumulated (PDE)", round(crossref.pde.iloc[2], 3)),
        ("Expected life (weeks, MC)", round(stats["expected_life_weeks"], 2)),
        ("Probability of gearing at least once (MC)", round(stats["prob_geared"], 4)),
        ("Investor delta (ETH, PDE)", round(greeks["delta_eth"], 3)),
        ("Investor gamma (ETH per 1% spot, PDE)", round(greeks["gamma_eth_per_1pct"], 4)),
        ("Investor vega (USDT per +1 vol, PDE)", round(greeks["vega_per_vol"], 2)),
        ("Investor skew (USDT per 1 vol/sd steeper, PDE)", round(greeks["skew_per_vol_per_sd"], 2)),
        ("PDE grid", "801 nodes in ln(S/F) on [-3, 1.5], 8 steps/day, CN + 4 Rannacher steps, cell-averaged KO"),
        ("MC", f"{args.paths:,} antithetic paths, 8 steps/day, log-Euler"),
    ], columns=["item", "value"])

    pd.set_option("display.width", 200)
    for title, df in [("summary", summary), ("engine cross-reference", crossref), ("no-KO check", check),
                      ("term-sheet sensitivity", sheet), ("market scenarios", market), ("spot ladder", ladder),
                      ("MC convergence", mc_conv), ("PDE convergence", pde_conv)]:
        if df is not None:
            print(f"\n{title}\n" + df.round(5).to_string(index=False))
    print(f"\nvanilla repricing, max |error|: PDE {vanilla.pde_err_vols.abs().max():.2f} vols, "
          f"MC {vanilla.mc_err_vols.abs().max():.2f} vols")

    plot_smiles(surface, quotes, out)
    plot_surfaces(surface, forward, out, int(t.fixing_days[-1]))
    plot_realized(hist, out)
    plot_pricing(engine, curve, stats, out)
    plot_ladder(ladder, out)
    plot_payoff(stats, out)
    if mc_conv is not None:
        plot_convergence(engine, mc_conv, pde_conv, out)

    sheets = {"summary": summary, "engine_crossref": crossref, "no_ko_check": check, "vanilla_repricing": vanilla,
              "termsheet_sensitivity": sheet, "market_scenarios": market, "spot_ladder": ladder,
              "value_vs_fp": curve, "ko_profile": ko_profile, "fixing_schedule": fixings,
              "sofr_ois_curve": ois.points.drop(columns=["maturity"]).assign(maturity=ois.points.maturity.dt.date),
              "svi_slices": surface.slice_table(), "clean_quotes": quotes,
              "mc_convergence": mc_conv, "pde_convergence": pde_conv}
    with pd.ExcelWriter(out / "pricing_results.xlsx", engine="openpyxl") as xl:
        for name, df in sheets.items():
            if df is not None:
                df.to_excel(xl, sheet_name=name, index=False)
        xl.book.properties.creator = AUTHOR
    print(f"\nresults written to {out}")


if __name__ == "__main__":
    main()
