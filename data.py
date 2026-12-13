"""Synthetic FMCG demand data (swap in M5 / Favorita for real work)."""
import numpy as np
import pandas as pd
from pathlib import Path

HOLIDAYS = pd.to_datetime(
    ["2023-01-01", "2023-05-29", "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25",
     "2024-01-01", "2024-05-27", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25"]
)


def make_synthetic_data(n_skus=20, days=730, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    macro = 100 + np.cumsum(rng.normal(0, 0.3, days))
    rows = []
    for i in range(n_skus):
        base = rng.uniform(20, 200)
        cat = f"cat_{i % 4}"
        price0 = rng.uniform(2, 20)
        promo = (rng.random(days) < 0.1).astype(int)
        hol = np.isin(dates, HOLIDAYS).astype(int)
        price = price0 * (1 - 0.2 * promo) * (1 + rng.normal(0, 0.01, days))
        comp = price0 * (1 + rng.normal(0, 0.03, days))
        trend = 50 + 20 * np.sin(np.arange(days) / 60) + rng.normal(0, 5, days)
        weekly = 1 + 0.25 * np.sin(2 * np.pi * dates.dayofweek / 7)
        yearly = 1 + 0.2 * np.sin(2 * np.pi * dates.dayofyear / 365)
        demand = (
            base * weekly * yearly * (1 + 0.6 * promo) * (1 + 0.3 * hol)
            * (comp / price) ** 0.5 * (1 + (trend - 50) / 400)
        )
        sales = rng.poisson(np.clip(demand, 1, None)).astype(float)
        rows.append(pd.DataFrame({
            "sku": f"sku_{i:03d}", "category": cat, "date": dates,
            "time_idx": np.arange(days), "sales": sales, "promo": promo,
            "holiday": hol.astype(str), "price": price, "competitor_price": comp,
            "web_trend": trend, "macro_index": macro,
            "month": dates.month.astype(str), "dow": dates.dayofweek.astype(str),
        }))
    return pd.concat(rows, ignore_index=True)


def load_data(path="data/sales.csv"):
    p = Path(path)
    if p.exists():
        df = pd.read_csv(p, parse_dates=["date"])
        for c in ["holiday", "month", "dow"]:
            df[c] = df[c].astype(str)
        return df
    p.parent.mkdir(exist_ok=True)
    df = make_synthetic_data()
    df.to_csv(p, index=False)
    return df


def wmape(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return np.abs(actual - pred).sum() / np.abs(actual).sum()
