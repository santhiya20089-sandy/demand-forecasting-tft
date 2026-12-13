"""Train a Temporal Fusion Transformer with pytorch-forecasting."""
import pickle
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pathlib import Path
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from data import load_data, wmape

ENCODER = 56
HORIZON = 14


def build_dataset(df, cutoff):
    return TimeSeriesDataSet(
        df[df.time_idx <= cutoff],
        time_idx="time_idx", target="sales", group_ids=["sku"],
        min_encoder_length=ENCODER // 2, max_encoder_length=ENCODER,
        min_prediction_length=1, max_prediction_length=HORIZON,
        static_categoricals=["sku", "category"],
        time_varying_known_categoricals=["holiday", "month", "dow"],
        time_varying_known_reals=["time_idx", "promo", "price", "competitor_price"],
        time_varying_unknown_reals=["sales", "web_trend", "macro_index"],
        target_normalizer=GroupNormalizer(groups=["sku"], transformation="softplus"),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )


if __name__ == "__main__":
    df = load_data()
    cutoff = df.time_idx.max() - HORIZON
    training = build_dataset(df, cutoff)
    validation = TimeSeriesDataSet.from_dataset(training, df, predict=True, stop_randomization=True)
    train_dl = training.to_dataloader(train=True, batch_size=64, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=128, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training, learning_rate=0.03, hidden_size=32, attention_head_size=4,
        dropout=0.1, hidden_continuous_size=16,
        loss=QuantileLoss([0.1, 0.5, 0.9]), reduce_on_plateau_patience=3,
    )
    trainer = pl.Trainer(
        max_epochs=20, accelerator="auto", gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=4)],
    )
    trainer.fit(tft, train_dl, val_dl)

    best = TemporalFusionTransformer.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    out = best.predict(val_dl, mode="prediction", return_y=True)
    print(f"TFT WMAPE (median forecast): {wmape(out.y[0].numpy(), out.output.numpy()):.4f}")

    Path("models").mkdir(exist_ok=True)
    trainer.save_checkpoint("models/tft.ckpt")
    with open("models/dataset_params.pkl", "wb") as f:
        pickle.dump(training.get_parameters(), f)
