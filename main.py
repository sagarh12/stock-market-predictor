"""
Stock Market Price Predictor
----------------------------
Trains an LSTM neural network on historical closing prices to predict the next
trading day's close. Reports RMSE and next-day directional accuracy on a held-out
test set, saves a predicted-vs-actual chart, and prints tomorrow's prediction.
"""

import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ----------------------------- Config -----------------------------
TICKER = "AAPL"
START = "2018-01-01"
END = "2024-12-31"
WINDOW = 60          # look-back window (trading days)
EPOCHS = 25
BATCH_SIZE = 32
TEST_RATIO = 0.2     # last 20% of history held out for testing


def make_sequences(series, window):
    """Turn a 1-D price series into (samples, window, 1) sequences + targets."""
    X, y = [], []
    for i in range(window, len(series)):
        X.append(series[i - window:i, 0])
        y.append(series[i, 0])
    return np.array(X), np.array(y)


def main():
    # ----------------------------- Load -----------------------------
    print(f"Downloading {TICKER} data ({START} → {END})...")
    df = yf.download(TICKER, start=START, end=END, progress=False)
    if df.empty:
        raise SystemExit("No data downloaded — check ticker / network.")
    close = df["Close"].values.reshape(-1, 1)

    # ------------ Scale (fit on TRAIN ONLY to avoid leakage) ------------
    split = int(len(close) * (1 - TEST_RATIO))
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(close[:split])
    scaled = scaler.transform(close)

    # --------------------------- Sequences ---------------------------
    X, y = make_sequences(scaled, WINDOW)
    seq_split = split - WINDOW
    X_train, y_train = X[:seq_split], y[:seq_split]
    X_test, y_test = X[seq_split:], y[seq_split:]
    X_train = X_train.reshape((X_train.shape[0], WINDOW, 1))
    X_test = X_test.reshape((X_test.shape[0], WINDOW, 1))

    # ----------------------------- Model -----------------------------
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(WINDOW, 1)),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(
        X_train, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_split=0.1, verbose=1,
    )

    # --------------------------- Evaluate ---------------------------
    pred = scaler.inverse_transform(model.predict(X_test))
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mape = float(np.mean(np.abs((actual - pred) / actual)) * 100)

    # Next-day directional accuracy: did we predict up/down correctly
    # relative to the previous day's actual close? (Price-only models tend to
    # sit near 50% here — predicting daily direction is genuinely hard.)
    prev = actual.flatten()[:-1]
    actual_dir = np.sign(actual.flatten()[1:] - prev)
    pred_dir = np.sign(pred.flatten()[1:] - prev)
    dir_acc = float(np.mean(actual_dir == pred_dir) * 100)

    print("\n----- Test results -----")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAPE: {mape:.2f}%  (mean absolute % error on held-out test set)")
    print(f"Next-day directional accuracy: {dir_acc:.1f}%")

    # ----------------------------- Plot -----------------------------
    plt.figure(figsize=(12, 6))
    plt.plot(actual, label="Actual", linewidth=1.5)
    plt.plot(pred, label="Predicted", linewidth=1.5)
    plt.title(f"{TICKER} — LSTM Predicted vs Actual Closing Price (test set)")
    plt.xlabel("Trading day (test period)")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("predictions.png", dpi=120)
    print("Saved chart → predictions.png")

    # ---------------------- Next-day prediction ----------------------
    last_window = scaled[-WINDOW:].reshape(1, WINDOW, 1)
    next_price = scaler.inverse_transform(model.predict(last_window))[0][0]
    print(f"\nPredicted next closing price for {TICKER}: ${next_price:.2f}")


if __name__ == "__main__":
    main()
