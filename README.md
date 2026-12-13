# AI Demand Forecasting with Temporal Fusion Transformer

Multi-horizon, explainable demand forecasting for an FMCG retailer (500+ SKUs, 50 distribution centers).
Target: 15-20% WMAPE reduction vs a moving-average baseline.

## Problem
Chronic stockouts (~$15M lost per year) and excess slow-moving inventory (~$25M tied up). The existing
moving-average system ignores promotions, competitor pricing and macroeconomic indicators.

## Approach
| Level | Models | File |
|---|---|---|
| Baseline | Moving average | `baseline.py` |
| Intermediate | XGBoost + lag/rolling/holiday features | `baseline.py` |
| Advanced | Temporal Fusion Transformer (p10/p50/p90) | `train_tft.py` |

- **Static features:** SKU, category
- **Known future inputs:** promo, holiday, price, competitor price, calendar
- **Unknown inputs:** sales lags, web trends, macro index

## Results (synthetic data, 14-day horizon)

| Model | WMAPE |
|---|---|
| Moving average (baseline) | ~0.25 |
| XGBoost | ~0.09 |
| Temporal Fusion Transformer | 0.0977 |

Both ML models reduce error by about 60% vs the baseline. Results are on generated data, so real-world
gains (for example on the M5 dataset) will be smaller. The TFT also gives p10/p50/p90 forecasts for uncertainty.

## Project files
| File | Purpose |
|---|---|
| `data.py` | Synthetic data generator, loader, WMAPE metric |
| `baseline.py` | Baseline + XGBoost, prints WMAPE improvement |
| `train_tft.py` | Trains the TFT and saves a checkpoint |
| `explain.py` | SHAP (XGBoost) + TFT variable importance |
| `app.py` | FastAPI `/forecast/{sku}` endpoint |
| `monitor.py` | PSI/KS drift detection + retrain trigger |
| `Dockerfile` | Container for deployment |

## Run
```bash
pip install -r requirements.txt
python baseline.py
python train_tft.py
python explain.py
uvicorn app:app --reload
```
Open `http://localhost:8000/docs` and try `/forecast/sku_000`.

## Docker
```bash
docker build -t demand-forecast .
docker run -p 8000:8000 demand-forecast
```

## Real data
Replace the synthetic data with the M5 (Walmart) or Favorita (Kaggle) dataset and save it as
`data/sales.csv` with the same columns as `data.py` produces.

## AWS deployment (free tier)
- Train on SageMaker Studio Lab (free GPU)
- Store datasets and models in S3
- Run the FastAPI container on EC2 t2.micro
- Schedule `monitor.py` with Lambda or cron and send metrics to CloudWatch

## Roadmap
- Multi-task TFT (sales + inventory)
- GNN for cross-product demand links
- LLM features from news and social sentiment
- Anomaly detection for supply disruptions

## Notes
- SHAP is applied to the XGBoost model. The TFT is explained through its built-in attention and variable selection weights.
- `/forecast` fills future promo and holiday inputs with defaults. In production, pass the real promotional calendar.
