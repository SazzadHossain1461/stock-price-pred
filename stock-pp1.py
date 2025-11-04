"""
Advanced PyTorch Stock Prediction
- Multi-feature (Open, High, Low, Close, Volume)
- Multi-layer Bidirectional LSTM + Dropout
- EarlyStopping & ModelCheckpoint
- Multi-step (N days) forecasting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import os

# ==============================
# CONFIG
# ==============================
CSV_PATH = "F:\My_Projects\stock-price-pred-ml\AT_and_T_historical_data.csv"  # Change path if needed
FEATURES = ["Open", "High", "Low", "Close", "Volume"]
TARGET = "Close"
WINDOW_SIZE = 60          # Lookback window (timesteps)
FUTURE_DAYS = 10           # Predict N future days
TEST_SPLIT = 0.2
EPOCHS = 40
BATCH_SIZE = 32
LR = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = "best_lstm_model.pt"

# ==============================
# 1. LOAD AND PREPARE DATA
# ==============================
df = pd.read_csv(CSV_PATH, parse_dates=["Date"], infer_datetime_format=True)
df = df.sort_values("Date").reset_index(drop=True)
df = df[["Date"] + FEATURES].dropna()

print(f"Data loaded: {len(df)} rows, Columns: {df.columns.tolist()}")
print(df.head())

# Plot Close price
sns.set(style="darkgrid")
plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["Close"])
plt.title("Close Price History")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# Scale all features
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[FEATURES])

# Function to create multistep sequences
def create_multistep_sequences(data, window_size=60, future_days=5):
    X, y = [], []
    for i in range(window_size, len(data) - future_days):
        X.append(data[i - window_size:i])
        y.append(data[i:i + future_days, FEATURES.index(TARGET)])
    return np.array(X), np.array(y)

X, y = create_multistep_sequences(scaled, WINDOW_SIZE, FUTURE_DAYS)
print(f"Sequences: X={X.shape}, y={y.shape}")

# Train/test split
split = int(len(X) * (1 - TEST_SPLIT))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

train_ds = TensorDataset(X_train, y_train)
test_ds = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# ==============================
# 2. MODEL DEFINITION
# ==============================
class BiLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2, future_days=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.fc = nn.Linear(hidden_size * 2, future_days)  # *2 for bidirectional

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last time step
        return self.fc(out)

# ==============================
# 3. TRAINING SETUP
# ==============================
model = BiLSTMModel(input_size=len(FEATURES), future_days=FUTURE_DAYS).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Early stopping variables
best_loss = float("inf")
patience = 5
wait = 0

# ==============================
# 4. TRAINING LOOP
# ==============================
train_losses = []
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.6f}")

    # Early stopping
    if avg_loss < best_loss:
        best_loss = avg_loss
        wait = 0
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"✅ Model improved and saved to {CHECKPOINT_PATH}")
    else:
        wait += 1
        if wait >= patience:
            print("⏹️ Early stopping triggered.")
            break

# Load best model
model.load_state_dict(torch.load(CHECKPOINT_PATH))

# ==============================
# 5. EVALUATION
# ==============================
model.eval()
with torch.no_grad():
    preds_scaled = model(X_test.to(DEVICE)).cpu().numpy()

# Inverse scale only target column
close_idx = FEATURES.index(TARGET)
# build dummy array for inverse scaling
def inverse_close(pred_scaled):
    dummy = np.zeros((len(pred_scaled), len(FEATURES)))
    dummy[:, close_idx] = pred_scaled
    return scaler.inverse_transform(dummy)[:, close_idx]

y_test_inv = inverse_close(y_test.numpy().reshape(-1, FUTURE_DAYS).flatten())
pred_inv = inverse_close(preds_scaled.reshape(-1, FUTURE_DAYS).flatten())

rmse = math.sqrt(mean_squared_error(y_test_inv, pred_inv))
print(f"\nTest RMSE: {rmse:.4f}")

# ==============================
# 6. VISUALIZATION
# ==============================
dates_test = df["Date"].iloc[-len(y_test_inv):]

plt.figure(figsize=(12, 5))
plt.plot(dates_test, y_test_inv, label="Actual", linewidth=2)
plt.plot(dates_test, pred_inv, label=f"{FUTURE_DAYS}-Day Forecast")
plt.title(f"Bidirectional LSTM {FUTURE_DAYS}-Day Forecast")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.tight_layout()
plt.show()

# Plot training loss
plt.figure()
plt.plot(train_losses, label="Training Loss")
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()
plt.show()
