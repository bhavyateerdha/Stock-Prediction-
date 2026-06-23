import os
import json
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

TICKER = 'AAPL'
PERIOD = '5y'
SEQUENCE_LENGTH = 60
EPOCHS = 20
BATCH_SIZE = 32
TRAIN_SPLIT = 0.8

os.makedirs('model', exist_ok=True)

print(f"Downloading {TICKER} ({PERIOD})...")
df = yf.download(TICKER, period=PERIOD, progress=False)
prices = df['Close'].values.reshape(-1, 1)
print(f"Loaded {len(prices)} trading days")

split_idx = int(len(prices) * TRAIN_SPLIT)
train_prices = prices[:split_idx]
test_prices = prices[split_idx - SEQUENCE_LENGTH:]

scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_prices)
test_scaled = scaler.transform(test_prices)

def make_sequences(data, seq_length):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(train_scaled, SEQUENCE_LENGTH)
X_test, y_test = make_sequences(test_scaled, SEQUENCE_LENGTH)
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

print(f"Training shape: {X_train.shape}, Test shape: {X_test.shape}")

model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(SEQUENCE_LENGTH, 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')

print("\nTraining LSTM...")
model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

print("\nEvaluating on test set...")
preds_scaled = model.predict(X_test, verbose=0)
preds = scaler.inverse_transform(preds_scaled)
actuals = scaler.inverse_transform(y_test.reshape(-1, 1))

mae = mean_absolute_error(actuals, preds)
mape = np.mean(np.abs((actuals - preds) / actuals)) * 100

actual_direction = np.diff(actuals.flatten()) > 0
pred_direction = np.diff(preds.flatten()) > 0
directional_acc = np.mean(actual_direction == pred_direction) * 100

baseline_preds = np.roll(actuals, 1)[1:]
baseline_mae = mean_absolute_error(actuals[1:], baseline_preds)

print(f"\n=== LSTM RESULTS ({TICKER}) ===")
print(f"MAE: ${mae:.2f}")
print(f"MAPE: {mape:.2f}%")
print(f"Directional Accuracy: {directional_acc:.1f}%")
print(f"\n=== BASELINE (predict tomorrow = today) ===")
print(f"MAE: ${baseline_mae:.2f}")
print(f"\nLSTM beats baseline by: ${baseline_mae - mae:.2f}")

model.save('model/model.keras')
joblib.dump(scaler, 'model/scaler.pkl')
with open('model/config.json', 'w') as f:
    json.dump({
        'ticker': TICKER,
        'sequence_length': SEQUENCE_LENGTH,
        'mae': float(mae),
        'mape': float(mape),
        'directional_accuracy': float(directional_acc),
        'baseline_mae': float(baseline_mae)
    }, f, indent=2)

print(f"\nSaved model + scaler + config to model/")