# Stock Market Price Predictor

> An LSTM neural network that predicts the next trading day's closing price from historical prices — with a proper train/test split, honest evaluation, and a predicted-vs-actual chart.

## What it does

1. Downloads historical daily prices for a ticker via `yfinance`
2. Scales and windows the data into 60-day look-back sequences
3. Trains a 2-layer **LSTM** (with dropout) on the earliest 80% of history
4. Evaluates on the held-out final 20% it never saw during training
5. Plots predicted vs actual prices and prints the next-day prediction

## Results

On a held-out test set for **AAPL** (2018–2024). Exact numbers vary per run since training is stochastic:

| Metric | Typical | Meaning |
|--------|---------|---------|
| **MAPE** | ~3–5% | Mean absolute % error — the model tracks the price *level* within a few percent |
| **RMSE** | ~$8–11 | Root mean squared error in dollars |
| **Directional accuracy** | ~40–50% | Whether next-day *up/down* is predicted correctly — close to random |

![Predicted vs actual closing price](predictions.png)

## Notes & limitations (read this)

The model predicts the **price level** well (low MAPE) but predicting **daily direction** is near coin-flip — this is the expected, well-documented result for models trained on price alone, because day-to-day moves are dominated by noise. Honestly: a low MAPE here largely reflects that tomorrow's price is close to today's, not a market edge. Realistic next steps to actually improve directional signal:

- Add features (volume, technical indicators, macro data, sentiment)
- Predict **returns** instead of raw price
- Compare against a naïve "tomorrow = today" baseline
- Walk-forward / time-series cross-validation

## Tech

Python · TensorFlow/Keras (LSTM) · scikit-learn · yfinance · matplotlib · NumPy

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Edit the config block at the top of `main.py` to change the ticker, date range, window size, or epochs.
