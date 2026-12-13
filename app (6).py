"""FastAPI service: GET /forecast/{sku}?horizon=14 returns p10/p50/p90 forecasts."""
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from data import load_data

app = FastAPI(title="Demand Forecasting API")
_state = {}


def _load():
    if not _state:
        _state["df"] = load_data()
        _state["params"] = pickle.load(open("models/dataset_params.pkl", "rb"))
        _state["model"] = TemporalFusionTransformer.load_from_checkpoint("models/tft.ckpt")
    return _state


def _extend(df_sku, horizon):
    """Append future rows; known inputs default to last values, no promo."""
    last = df_sku.iloc[-1]
    rows = []
    for i in range(1, horizon + 1):
        d = last["date"] + pd.Timedelta(days=i)
        r = last.copy()
        r["date"], r["time_idx"] = d, last["time_idx"] + i
        r["promo"], r["holiday"] = 0, "0"
        r["month"], r["dow"] = str(d.month), str(d.dayofweek)
        rows.append(r)
    return pd.concat([df_sku, pd.DataFrame(rows)], ignore_index=True)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/forecast/{sku}")
def forecast(sku: str, horizon: int = 14):
    s = _load()
    df = s["df"]
    if sku not in set(df.sku):
        raise HTTPException(404, f"Unknown SKU {sku}")
    horizon = min(horizon, 14)
    data = _extend(df[df.sku == sku].tail(120).reset_index(drop=True), horizon)
    ds = TimeSeriesDataSet.from_parameters(s["params"], data, predict=True, stop_randomization=True)
    dl = ds.to_dataloader(train=False, batch_size=1, num_workers=0)
    q = s["model"].predict(dl, mode="quantiles").numpy()[0]
    start = data["date"].iloc[-horizon]
    return {
        "sku": sku,
        "forecast": [
            {"date": str((start + pd.Timedelta(days=i)).date()),
             "p10": float(q[i][0]), "p50": float(q[i][1]), "p90": float(q[i][2])}
            for i in range(horizon)
        ],
    }
