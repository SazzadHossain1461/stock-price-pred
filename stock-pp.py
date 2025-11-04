"""
Stock price prediction using SimpleRNN and LSTM (Keras/TensorFlow)
Reads: /mnt/data/AT_and_T_historical_data.csv
Requires: numpy, pandas, matplotlib, seaborn, scikit-learn, tensorflow
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import math
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, SimpleRNN

# Optional seaborn style (matplotlib does actual plotting)
sns.set(style="darkgrid", rc={"figure.figsize": (12, 5)})

# ==========================
# Config / Hyperparameters
# ==========================
CSV_PATH = "F:\My_Projects\stock-price-pred-ml\AT_and_T_historical_data.csv"  # change if your file elsewhere
DATE_COL = "Date"
PRICE_COL = "Close"
WINDOW_SIZE = 60        # lookback window (timesteps)
TEST_SPLIT = 0.2        # fraction of data used for test
EPOCHS = 20             # increase for better results (longer training)
BATCH_SIZE = 32
SAVE_MODELS = True
RNN_MODEL_PATH = "./simple_rnn_model.h5"
LSTM_MODEL_PATH = "./lstm_model.h5"

# ==========================
# 1) Load and inspect data
# ==========================
df = pd.read_csv(CSV_PATH, parse_dates=[DATE_COL], infer_datetime_format=True)
df = df.sort_values(DATE_COL).reset_index(drop=True)
if PRICE_COL not in df.columns:
    raise ValueError(f"Expected column '{PRICE_COL}' not found in CSV. Columns: {df.columns.tolist()}")

df = df[[DATE_COL, PRICE_COL]].dropna().reset_index(drop=True)
print("Data range:", df[DATE_COL].min(), "to", df[DATE_COL].max())
print("Number of rows:", len(df))
print(df.head())

# Quick plot of Close price
plt.figure()
plt.plot(df[DATE_COL], df[PRICE_COL])
plt.title("Close Price History")
plt.xlabel("Date")
plt.ylabel("Price")
plt.tight_layout()
plt.show()

# =================================
# 2) Prepare data (scaling + windows)
# =================================
prices = df[PRICE_COL].values.reshape(-1, 1)

scaler = MinMaxScaler(feature_range=(0, 1))
prices_scaled = scaler.fit_transform(prices)

def create_sequences(data, window_size=60):
    X = []
    y = []
    for i in range(window_size, len(data)):
        X.append(data[i-window_size:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(prices_scaled, WINDOW_SIZE)
print("Total sequences:", X.shape[0])

# Train/test split
split_idx = int(X.shape[0] * (1 - TEST_SPLIT))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# reshape to [samples, timesteps, features]
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)

# helper to invert scaling
def inv_scale(scaled_values):
    scaled_values = np.array(scaled_values).reshape(-1, 1)
    return scaler.inverse_transform(scaled_values).reshape(-1)

# ==========================
# 3) Build models
# ==========================
def build_simple_rnn(input_shape):
    model = Sequential([
        SimpleRNN(50, input_shape=input_shape, return_sequences=False),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def build_lstm(input_shape):
    model = Sequential([
        LSTM(50, input_shape=input_shape, return_sequences=False),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# ==========================
# 4) Train models
# ==========================
rnn = build_simple_rnn((WINDOW_SIZE, 1))
print(rnn.summary())
print("Training SimpleRNN...")
history_rnn = rnn.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                      validation_data=(X_test, y_test), verbose=1)

lstm = build_lstm((WINDOW_SIZE, 1))
print(lstm.summary())
print("Training LSTM...")
history_lstm = lstm.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                        validation_data=(X_test, y_test), verbose=1)

# ==========================
# 5) Predict & Evaluate
# ==========================
pred_rnn_scaled = rnn.predict(X_test).reshape(-1)
pred_lstm_scaled = lstm.predict(X_test).reshape(-1)

pred_rnn = inv_scale(pred_rnn_scaled)
pred_lstm = inv_scale(pred_lstm_scaled)
y_test_orig = inv_scale(y_test)

rmse_rnn = math.sqrt(mean_squared_error(y_test_orig, pred_rnn))
rmse_lstm = math.sqrt(mean_squared_error(y_test_orig, pred_lstm))

print(f"SimpleRNN RMSE: {rmse_rnn:.4f}")
print(f"LSTM RMSE: {rmse_lstm:.4f}")

# ==========================
# 6) Plot results
# ==========================
# Plot training losses
plt.figure()
plt.plot(history_rnn.history['loss'], label='RNN train loss')
plt.plot(history_rnn.history['val_loss'], label='RNN val loss')
plt.plot(history_lstm.history['loss'], label='LSTM train loss')
plt.plot(history_lstm.history['val_loss'], label='LSTM val loss')
plt.title("Training & Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()
plt.show()

# Plot actual vs predictions on test set
dates_test = df[DATE_COL].iloc[-len(y_test_orig):].values

plt.figure()
plt.plot(dates_test, y_test_orig, label='Actual')
plt.plot(dates_test, pred_rnn, label='SimpleRNN Pred')
plt.plot(dates_test, pred_lstm, label='LSTM Pred')
plt.title("Actual vs Predicted (Test Set)")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()

# Create result table for last n rows
result_df = pd.DataFrame({
    "Date": dates_test,
    "Actual": y_test_orig,
    "Pred_RNN": pred_rnn,
    "Pred_LSTM": pred_lstm
})
print(result_df.tail(12))

# ==========================
# 7) Save models
# ==========================
if SAVE_MODELS:
    rnn.save(RNN_MODEL_PATH)
    lstm.save(LSTM_MODEL_PATH)
    print(f"Saved models to:\n  {os.path.abspath(RNN_MODEL_PATH)}\n  {os.path.abspath(LSTM_MODEL_PATH)}")

# ==========================
# NOTES & TIPS
# ==========================
# - Increase EPOCHS for better performance (but slower).
# - Try different WINDOW_SIZE (e.g., 30, 90) to capture more/less history.
# - You can add more layers, dropout, or bidirectional layers for better learning.
# - For multi-feature models, include other columns like Open, High, Low, Volume.
# - For production or hyperparameter search, use callbacks (EarlyStopping, ModelCheckpoint).
