"""Baseline (moving average) vs XGBoost with lag features. Saves XGBoost model."""
import joblib
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor
from data import load_data, wmape

HORIZON = 14
FEATURES = ["promo", "price", "competitor_price", "web_trend", "macro_index",
            "lag_7", "lag_14", "lag_28", "roll_7", "roll_28", "dow_i", "month_i", "holiday_i"]


def add_features(df):
    df = df.sort_values(["sku", "time_idx"]).copy()
    g = df.groupby("sku")["sales"]
    for l in (7, 14, 28):
        df[f"lag_{l}"] = g.shift(l)
    df["roll_7"] = g.shift(7).rolling(7).mean().reset_index(level=0, drop=True)
    df["roll_28"] = g.shift(7).rolling(28).mean().reset_index(level=0, drop=True)
    df["dow_i"] = df["dow"].astype(int)
    df["month_i"] = df["month"].astype(int)
    df["holiday_i"] = df["holiday"].astype(int)
    return df.dropna()


if __name__ == "__main__":
    df = load_data()
    cutoff = df.time_idx.max() - HORIZON
    # Baseline: mean of last 28 days before cutoff
    hist = df[df.time_idx <= cutoff]
    ma = hist[hist.time_idx > cutoff - 28].groupby("sku")["sales"].mean()
    test = df[df.time_idx > cutoff]
    base_pred = test["sku"].map(ma)
    base_score = wmape(test["sales"], base_pred)

    feat = add_features(df)
    train, val = feat[feat.time_idx <= cutoff], feat[feat.time_idx > cutoff]
    model = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8)
    model.fit(train[FEATURES], train["sales"])
    xgb_score = wmape(val["sales"], model.predict(val[FEATURES]))

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/xgb.pkl")
    print(f"Moving-average WMAPE: {base_score:.4f}")
    print(f"XGBoost WMAPE:        {xgb_score:.4f}")
    print(f"Improvement:          {(1 - xgb_score / base_score) * 100:.1f}%")
