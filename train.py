import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

df = pd.read_csv("flight_data.csv")

print(df.shape)
print(df.head())
print(df.describe())
print(df["target_x"].nunique())

features = ["x", "y", "velocity_x", "velocity_y", "target_x", "target_y"]

df["flight"] = df.index // 500

print(df["flight"].nunique()) # how many distinct flights
print(df.groupby("flight")["target_x"].nunique().unique()) # how many targets in each flight (should be 1 for each)


rng = np.random.default_rng(42)
flight_order = rng.permutation(20)

train_flights = flight_order[:12]
val_flights = flight_order[12:16]
test_flights = flight_order[16:]

train = df[df["flight"].isin(train_flights)]
val = df[df["flight"].isin(val_flights)]
test = df[df["flight"].isin(test_flights)]

print(train.shape, val.shape, test.shape)

label = ["thrust_x", "thrust_y"]

X_train = train[features]
y_train = train[label]

X_val = val[features]
y_val = val[label]

X_test = test[features]
y_test = test[label]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print(X_train_scaled.shape, y_train.shape)


X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32)

print(X_train_tensor.shape, y_train_tensor.shape)

torch.manual_seed(42)

model = nn.Sequential(nn.Linear(6,16), nn.ReLU(), nn.Linear(16,16), nn.ReLU(), nn.Linear(16,2))

print(model)
print(sum(p.numel() for p in model.parameters()))

loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

train_losses = []
val_losses  = []

for epoch in range(2000):
    optimizer.zero_grad()
    predictions = model(X_train_tensor)
    loss = loss_fn(predictions, y_train_tensor)
    loss.backward()
    optimizer.step()

    with torch.no_grad():  #don't record gradients for backpropagation 
        val_loss = loss_fn(model(X_val_tensor), y_val_tensor)

    train_losses.append(loss.item()) # .item() converts tensor element to a Python float number
    val_losses.append(val_loss.item())

    if epoch % 100 == 0:
        print(epoch, round(loss.item(), 4), round(val_loss.item(), 4))

with torch.no_grad():
    val_pred = model(X_val_tensor)

print("val MAE  (N):", (val_pred - y_val_tensor).abs().mean().item())
print("per output:", (val_pred - y_val_tensor).abs().mean(dim=0)) #dim=0 gives one value per output



plt.figure()
plt.plot(train_losses, label="train")
plt.plot(val_losses, label="validation")
plt.xlabel("epoch")
plt.ylabel("MSE loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.yscale("log")  # scape the y-axis to see the loss curves better (without it the early drop flattens the rest)
plt.savefig("loss_curves.png")
plt.show()
