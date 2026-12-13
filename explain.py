"""Explainability: SHAP on XGBoost + TFT built-in variable importance."""
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_data
from baseline import add_features, FEATURES


def shap_xgboost():
    model = joblib.load("models/xgb.pkl")
    feat = add_features(load_data()).sample(2000, random_state=0)
    values = shap.TreeExplainer(model).shap_values(feat[FEATURES])
    shap.summary_plot(values, feat[FEATURES], show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=150)
    print("Saved shap_summary.png")


def tft_importance():
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    import pickle
    df = load_data()
    params = pickle.load(open("models/dataset_params.pkl", "rb"))
    ds = TimeSeriesDataSet.from_parameters(params, df, predict=True, stop_randomization=True)
    dl = ds.to_dataloader(train=False, batch_size=128, num_workers=0)
    model = TemporalFusionTransformer.load_from_checkpoint("models/tft.ckpt")
    raw = model.predict(dl, mode="raw", return_x=True)
    interp = model.interpret_output(raw.output, reduction="sum")
    figs = model.plot_interpretation(interp)
    for name, fig in figs.items():
        fig.savefig(f"tft_{name}.png", dpi=150)
    print("Saved TFT interpretation plots")


if __name__ == "__main__":
    shap_xgboost()
    tft_importance()
