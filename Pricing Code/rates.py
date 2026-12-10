"""SOFR OIS discount curve.

Author: D. Allen
"""
import numpy as np
import pandas as pd

TENOR_MONTHS = {"1M": 1, "2M": 2, "3M": 3, "6M": 6, "9M": 9, "1Y": 12}


class OISCurve:
    """SOFR OIS curve: DF = 1 / (1 + r * days / 360) per quote, continuous zero rates interpolated linearly."""

    def __init__(self, quotes, valuation_date, bump_bp=0.0):
        self.raw = quotes
        self.valuation_date = pd.Timestamp(valuation_date).normalize()
        self.bump_bp = bump_bp

        q = quotes.copy()
        q["maturity"] = [self.valuation_date + pd.DateOffset(months=TENOR_MONTHS[t]) for t in q.Tenor]
        q["days"] = (q.maturity - self.valuation_date).dt.days
        q["rate"] = q.Rate + bump_bp / 1e4
        q["df"] = 1 / (1 + q.rate * q.days / 360)
        q["t"] = q.days / 365
        q["zero_rate"] = -np.log(q.df) / q.t
        self.points = q.sort_values("t").reset_index(drop=True)

    @classmethod
    def from_csv(cls, path, valuation_date):
        return cls(pd.read_csv(path), valuation_date)

    def zero_rate(self, t):
        return np.interp(t, self.points.t, self.points.zero_rate)

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero_rate(t) * t)

    def shifted(self, bp):
        return OISCurve(self.raw, self.valuation_date, self.bump_bp + bp)

    @property
    def label(self):
        src = ", ".join(sorted(self.raw.Source.unique()))
        date = self.raw["Quote date"].iloc[0]
        return f"USD SOFR OIS {'/'.join(self.points.Tenor)} ({src}, {date})"
