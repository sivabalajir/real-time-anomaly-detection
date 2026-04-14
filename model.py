import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Load data
df = pd.read_csv("processed_metrics.csv")

features = ["cpu_percent", "memory_percent", "disk_percent", "network_total"]

data = df[features].values

# Normalize
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Create sequences
def create_sequences(data, seq_len=5):
    sequences = []
    for i in range(len(data) - seq_len):
        sequences.append(data[i:i+seq_len])
    return np.array(sequences)

seq_len = 5
sequences = create_sequences(data_scaled, seq_len)

# Convert to tensor
X = torch.tensor(sequences, dtype=torch.float32)

# LSTM Autoencoder
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, 16, batch_first=True)
        self.decoder = nn.LSTM(16, input_dim, batch_first=True)

    def forward(self, x):
        encoded, _ = self.encoder(x)
        decoded, _ = self.decoder(encoded)
        return decoded

model = LSTMAutoencoder(input_dim=len(features))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Train
epochs = 10

for epoch in range(epochs):
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, X)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# Detect anomaly
with torch.no_grad():
    reconstructed = model(X)
    loss = ((X - reconstructed) ** 2).mean(dim=(1,2))

threshold = loss.mean() + 2 * loss.std()

print("\nAnomaly Threshold:", threshold.item())

anomalies = loss > threshold

print("Anomaly Points:", anomalies.sum().item())