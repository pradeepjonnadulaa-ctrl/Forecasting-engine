"""
lstm_model.py
-------------
LSTM-based time series forecasting using TensorFlow/Keras.
Implements sequence creation, no-leakage train/val/test split,
early stopping, and multi-step forecasting.

Author: Pradeep Jonnadula
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# TensorFlow imports — gracefully fail if not installed
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[LSTM] WARNING: TensorFlow not installed. Run: pip install tensorflow")


# ─── SEQUENCE BUILDER ────────────────────────────────────────────────────────
def create_sequences(
    data: np.ndarray,
    lookback: int = 60,
    horizon: int  = 1
) -> tuple:
    """
    Convert a 1-D time series array into supervised learning sequences.

    This is the core preprocessing step for LSTM.
    For each index i, we use the previous `lookback` values to predict
    the next `horizon` values.

    Example with lookback=3, horizon=1:
        [10, 11, 12] → [13]
        [11, 12, 13] → [14]
        ... etc.

    NO DATA LEAKAGE: future values are never included in any input sequence.

    Parameters
    ----------
    data     : 1-D numpy array (scaled Close prices)
    lookback : number of past timesteps to look at
    horizon  : number of future timesteps to predict

    Returns
    -------
    X : shape (samples, lookback, 1)
    y : shape (samples, horizon)
    """
    X, y = [], []
    for i in range(lookback, len(data) - horizon + 1):
        X.append(data[i - lookback : i])
        y.append(data[i : i + horizon])

    X = np.array(X).reshape(-1, lookback, 1)  # LSTM expects 3D input
    y = np.array(y)

    return X, y


# ─── LSTM MODEL CLASS ─────────────────────────────────────────────────────────
class LSTMForecaster:
    """
    Two-layer stacked LSTM with Dropout regularisation.
    Includes early stopping and learning-rate scheduling to prevent overfitting.
    """

    def __init__(
        self,
        lookback:     int   = 60,
        horizon:      int   = 1,
        units:        int   = 64,
        dropout:      float = 0.20,
        learning_rate: float = 0.001,
        epochs:       int   = 100,
        batch_size:   int   = 32,
    ):
        if not TF_AVAILABLE:
            raise ImportError("Install TensorFlow: pip install tensorflow")

        self.lookback       = lookback
        self.horizon        = horizon
        self.units          = units
        self.dropout        = dropout
        self.learning_rate  = learning_rate
        self.epochs         = epochs
        self.batch_size     = batch_size

        self.model          = None
        self.history        = None
        self.min_val        = None
        self.max_val        = None
        self._train_data    = None

    # ── Build architecture ────────────────────────────────────────────────────
    def _build_model(self) -> Sequential:
        """
        Architecture: Input → LSTM(64) → Dropout → LSTM(32) → Dropout → Dense(1)

        Using two stacked LSTM layers captures both short-term patterns (layer 1)
        and longer-term temporal dependencies (layer 2).
        Dropout(0.2) prevents overfitting by randomly zeroing 20% of neurons
        during training.
        """
        model = Sequential([
            Input(shape=(self.lookback, 1)),

            LSTM(self.units, return_sequences=True),
            Dropout(self.dropout),

            LSTM(self.units // 2, return_sequences=False),
            Dropout(self.dropout),

            Dense(self.horizon)
        ])

        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss="mean_squared_error",
            metrics=["mae"]
        )

        model.summary()
        return model

    # ── Fit ───────────────────────────────────────────────────────────────────
    def fit(
        self,
        train: pd.Series,
        val:   pd.Series = None,
        verbose: int = 1
    ) -> "LSTMForecaster":
        """
        Scale → create sequences → train with early stopping.

        Parameters
        ----------
        train   : training price series (pd.Series)
        val     : optional validation series — if None, 10% of train is used
        verbose : 0 = silent, 1 = progress bar, 2 = one line per epoch
        """
        self._train_data = train

        # ── Scale to [0, 1] ───────────────────────────────────────────────────
        # IMPORTANT: fit scaler on TRAINING set only — never on val/test
        self.min_val = train.min()
        self.max_val = train.max()

        train_scaled = self._scale(train.values)

        if val is not None:
            val_scaled = self._scale(val.values)
        else:
            # Use last 10% of training data as validation
            split = int(len(train_scaled) * 0.90)
            val_scaled   = train_scaled[split:]
            train_scaled = train_scaled[:split]

        # ── Create supervised sequences ────────────────────────────────────────
        X_train, y_train = create_sequences(train_scaled, self.lookback, self.horizon)
        X_val,   y_val   = create_sequences(val_scaled,   self.lookback, self.horizon)

        print(f"\n[LSTM] Training shapes: X={X_train.shape}, y={y_train.shape}")
        print(f"[LSTM] Validation  shapes: X={X_val.shape},   y={y_val.shape}")

        # ── Build and train ────────────────────────────────────────────────────
        self.model = self._build_model()

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,           # stop if val loss doesn't improve for 10 epochs
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,            # halve LR when plateau detected
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]

        print(f"\n[LSTM] Training up to {self.epochs} epochs (early stopping enabled)...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=verbose
        )

        final_epoch = len(self.history.history["loss"])
        final_loss  = self.history.history["val_loss"][-1]
        print(f"\n[LSTM] ✓ Training complete. Epochs run: {final_epoch} | Final val_loss: {final_loss:.6f}")

        return self

    # ── Forecast ─────────────────────────────────────────────────────────────
    def forecast(self, steps: int, last_sequence: np.ndarray = None) -> pd.Series:
        """
        Iterative multi-step forecast.

        We predict one step at a time, then feed that prediction back as input
        for the next step. This is called "recursive forecasting."

        Parameters
        ----------
        steps         : number of future time steps to predict
        last_sequence : optional seed sequence of shape (lookback,)
                        If None, uses the end of the training data.

        Returns
        -------
        pd.Series of forecasted prices in original (unscaled) units
        """
        assert self.model is not None, "Call .fit() first"

        if last_sequence is None:
            # Use the last `lookback` values of training data as the seed
            seed = self._scale(self._train_data.values[-self.lookback:])
        else:
            seed = self._scale(last_sequence)

        current_seq = seed.copy().reshape(1, self.lookback, 1)
        predictions = []

        for _ in range(steps):
            pred = self.model.predict(current_seq, verbose=0)[0, 0]
            predictions.append(pred)

            # Slide the window: drop oldest, append new prediction
            current_seq = np.roll(current_seq, shift=-1, axis=1)
            current_seq[0, -1, 0] = pred

        # Inverse-scale back to original price range
        predictions_original = self._inverse_scale(np.array(predictions))

        # Build a proper DatetimeIndex for the forecast period
        last_date  = self._train_data.index[-1]
        freq       = pd.infer_freq(self._train_data.index) or "B"
        future_idx = pd.date_range(start=last_date, periods=steps + 1, freq=freq)[1:]

        return pd.Series(predictions_original, index=future_idx, name="LSTM_Forecast")

    # ── Predict on known data (for backtesting) ────────────────────────────────
    def predict_on_series(self, series: pd.Series) -> np.ndarray:
        """
        Generate in-sample predictions on a known series.
        Used to compute metrics against actual test data.
        """
        assert self.model is not None, "Call .fit() first"

        scaled = self._scale(series.values)
        X, _   = create_sequences(scaled, self.lookback, self.horizon)
        preds  = self.model.predict(X, verbose=0).flatten()

        return self._inverse_scale(preds)

    # ── Scaling helpers ───────────────────────────────────────────────────────
    def _scale(self, arr: np.ndarray) -> np.ndarray:
        return (arr - self.min_val) / (self.max_val - self.min_val)

    def _inverse_scale(self, arr: np.ndarray) -> np.ndarray:
        return arr * (self.max_val - self.min_val) + self.min_val

    # ── Plot training history ─────────────────────────────────────────────────
    def plot_training_history(self, save_path: str = None):
        """Plot train vs val loss curves. Useful for diagnosing overfitting."""
        assert self.history is not None, "Model must be trained first."

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(self.history.history["loss"],     label="Train Loss",      color="#1f77b4")
        axes[0].plot(self.history.history["val_loss"], label="Validation Loss", color="#ff7f0e")
        axes[0].set_title("MSE Loss over Epochs")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("MSE")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.history.history["mae"],     label="Train MAE",      color="#1f77b4")
        axes[1].plot(self.history.history["val_mae"], label="Validation MAE", color="#ff7f0e")
        axes[1].set_title("MAE over Epochs")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MAE ($)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.suptitle("LSTM Training History", fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[LSTM] Training history saved → {save_path}")
        else:
            plt.show()
        plt.close()


# ─── QUICK TEST ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Simulate stock-like data without yfinance
    np.random.seed(42)
    n      = 400
    prices = pd.Series(
        100 + np.cumsum(np.random.randn(n) * 0.5),
        index=pd.date_range("2020-01-01", periods=n, freq="B")
    )

    train = prices.iloc[:300]
    val   = prices.iloc[300:350]
    test  = prices.iloc[350:]

    lstm = LSTMForecaster(lookback=30, epochs=20)
    lstm.fit(train, val)

    fc = lstm.forecast(steps=len(test))
    print("\nFirst 5 LSTM forecasts:")
    print(fc.head())
