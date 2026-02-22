"""
evaluator.py
------------
Model evaluation, comparison, and visualization.
Computes RMSE, MAE, MAPE, and Directional Accuracy for both models.
Generates publication-quality comparison charts.

Author: Pradeep Jonnadula
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec


# ─── METRICS ─────────────────────────────────────────────────────────────────
def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error — penalises large errors heavily."""
    return np.sqrt(np.mean((actual - predicted) ** 2))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error — average magnitude of errors."""
    return np.mean(np.abs(actual - predicted))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error — scale-independent.
    Expressed as a percentage. Lower is better.
    MAPE < 10% is generally considered excellent for stock forecasting.
    """
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def directional_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Percentage of times the model correctly predicts whether price goes UP or DOWN.
    Random chance = 50%. A good model should exceed 55%.
    """
    actual_dir    = np.diff(actual)
    predicted_dir = np.diff(predicted)
    correct       = np.sign(actual_dir) == np.sign(predicted_dir)
    return correct.mean() * 100


def compute_all_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str = "Model"
) -> dict:
    """Compute all evaluation metrics and return as a dict."""
    metrics = {
        "model":      model_name,
        "RMSE":       round(rmse(actual, predicted), 4),
        "MAE":        round(mae(actual, predicted), 4),
        "MAPE (%)":   round(mape(actual, predicted), 4),
        "Dir. Acc (%)": round(directional_accuracy(actual, predicted), 2),
        "n_samples":  len(actual)
    }

    print(f"\n[Evaluator] ── {model_name} Metrics ──────────────────")
    for k, v in metrics.items():
        if k not in ("model", "n_samples"):
            print(f"  {k:<18}: {v}")

    return metrics


# ─── COMPARISON TABLE ────────────────────────────────────────────────────────
def compare_models(metrics_list: list) -> pd.DataFrame:
    """
    Print a side-by-side comparison of all models.

    Parameters
    ----------
    metrics_list : list of dicts from compute_all_metrics()

    Returns
    -------
    pd.DataFrame ranked by RMSE
    """
    df = pd.DataFrame(metrics_list).set_index("model")
    df = df.sort_values("RMSE")

    print("\n" + "=" * 55)
    print("  MODEL COMPARISON REPORT")
    print("=" * 55)
    print(df.to_string())
    print("=" * 55)

    winner = df.index[0]
    print(f"\n  🏆 Best model by RMSE: {winner}")
    print(f"  📉 RMSE difference: {df['RMSE'].iloc[1] - df['RMSE'].iloc[0]:.4f}")

    return df


# ─── VISUALISATIONS ──────────────────────────────────────────────────────────
def plot_forecast_comparison(
    train:           pd.Series,
    test:            pd.Series,
    arima_forecast:  pd.Series,
    lstm_forecast:   pd.Series,
    ticker:          str  = "Stock",
    save_path:       str  = None
):
    """
    Main comparison chart:
        - Historical prices (training period)
        - Actual test prices
        - ARIMA forecast
        - LSTM forecast

    This is the hero chart for your portfolio README and resume.
    """
    fig = plt.figure(figsize=(14, 8))
    gs  = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

    # ── Top: Full forecast comparison ─────────────────────────────────────────
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.plot(train.index[-120:], train.values[-120:],
                 color="#2d6a9f", linewidth=1.5, label="Historical Price", alpha=0.8)
    ax_main.plot(test.index,         test.values,
                 color="#2e7d32", linewidth=2.0, label="Actual (Test)",    alpha=0.9)
    ax_main.plot(arima_forecast.index, arima_forecast.values,
                 color="#e53935",  linewidth=1.8, label="ARIMA Forecast",  linestyle="--")
    ax_main.plot(lstm_forecast.index,  lstm_forecast.values,
                 color="#f57c00",  linewidth=1.8, label="LSTM Forecast",   linestyle="-.")

    ax_main.axvline(test.index[0], color="gray", linestyle=":", alpha=0.6, linewidth=1.2)
    ax_main.text(test.index[0], ax_main.get_ylim()[0],
                 " Forecast Start", fontsize=9, color="gray", va="bottom")

    ax_main.set_title(f"{ticker} — ARIMA vs LSTM Forecast Comparison",
                      fontsize=14, fontweight="bold", pad=12)
    ax_main.set_ylabel("Price (USD)")
    ax_main.legend(loc="upper left", fontsize=9)
    ax_main.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_main.grid(True, alpha=0.25)

    # ── Bottom-left: Residuals plot ────────────────────────────────────────────
    ax_res = fig.add_subplot(gs[1, 0])
    common_idx = test.index[:min(len(arima_forecast), len(lstm_forecast), len(test))]
    arima_err  = (test.loc[common_idx].values - arima_forecast[:len(common_idx)].values)
    lstm_err   = (test.loc[common_idx].values - lstm_forecast[:len(common_idx)].values)

    ax_res.bar(range(len(arima_err)), arima_err,
               color="#e53935", alpha=0.5, label="ARIMA Error", width=0.4)
    ax_res.bar([x + 0.4 for x in range(len(lstm_err))], lstm_err,
               color="#f57c00", alpha=0.5, label="LSTM Error",  width=0.4)
    ax_res.axhline(0, color="black", linewidth=0.8)
    ax_res.set_title("Forecast Errors (Actual − Predicted)", fontsize=11)
    ax_res.set_xlabel("Trading Day")
    ax_res.set_ylabel("Error ($)")
    ax_res.legend(fontsize=8)
    ax_res.grid(True, alpha=0.25)

    # ── Bottom-right: Metrics bar chart ────────────────────────────────────────
    ax_met = fig.add_subplot(gs[1, 1])
    n_pts   = len(common_idx)
    a_vals  = test.loc[common_idx].values
    metrics_arima = {
        "RMSE":      rmse(a_vals, arima_forecast[:n_pts].values),
        "MAE":       mae(a_vals,  arima_forecast[:n_pts].values),
        "MAPE (%)":  mape(a_vals, arima_forecast[:n_pts].values),
    }
    metrics_lstm = {
        "RMSE":      rmse(a_vals, lstm_forecast[:n_pts].values),
        "MAE":       mae(a_vals,  lstm_forecast[:n_pts].values),
        "MAPE (%)":  mape(a_vals, lstm_forecast[:n_pts].values),
    }

    x      = np.arange(3)
    width  = 0.35
    bars1  = ax_met.bar(x - width/2, list(metrics_arima.values()),
                        width, label="ARIMA", color="#e53935", alpha=0.8)
    bars2  = ax_met.bar(x + width/2, list(metrics_lstm.values()),
                        width, label="LSTM",  color="#f57c00", alpha=0.8)

    ax_met.set_xticks(x)
    ax_met.set_xticklabels(list(metrics_arima.keys()), fontsize=9)
    ax_met.set_title("Error Metrics: ARIMA vs LSTM", fontsize=11)
    ax_met.set_ylabel("Value (lower = better)")
    ax_met.legend(fontsize=8)
    ax_met.grid(True, alpha=0.25, axis="y")

    for bar in bars1:
        ax_met.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    for bar in bars2:
        ax_met.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle(
        f"Financial Time-Series Forecasting Engine  |  {ticker}",
        fontsize=15, fontweight="bold", y=1.01
    )

    if save_path:
        plt.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"[Evaluator] Chart saved → {save_path}")
    else:
        plt.show()
    plt.close()


def plot_metrics_summary(
    comparison_df: pd.DataFrame,
    save_path: str = None
):
    """Horizontal bar chart of model performance metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    metrics   = ["RMSE", "MAE", "MAPE (%)"]
    colors    = ["#e53935", "#f57c00"]

    for i, metric in enumerate(metrics):
        vals   = comparison_df[metric]
        bars   = axes[i].barh(comparison_df.index, vals,
                              color=colors[:len(comparison_df)], alpha=0.85, edgecolor="white")
        axes[i].set_title(metric, fontsize=12, fontweight="bold")
        axes[i].set_xlabel("Value (lower = better)")
        axes[i].grid(True, alpha=0.25, axis="x")
        for bar in bars:
            w = bar.get_width()
            axes[i].text(w * 1.01, bar.get_y() + bar.get_height()/2,
                         f"{w:.3f}", va="center", fontsize=9)

    plt.suptitle("Model Performance Summary", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


# ─── QUICK TEST ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(42)
    n       = 60
    actual  = np.cumsum(np.random.randn(n)) + 150
    arima_p = actual + np.random.randn(n) * 2
    lstm_p  = actual + np.random.randn(n) * 1.5

    m1 = compute_all_metrics(actual, arima_p, "ARIMA")
    m2 = compute_all_metrics(actual, lstm_p,  "LSTM")

    compare_models([m1, m2])
