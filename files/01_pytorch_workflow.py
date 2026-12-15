import torch
from torch import nn  # Neutral network
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Data (Prepare and loading)
# create parameter
w = 0.7
bias = 0.3

start = 0
end = 1
step = 0.02

x = torch.arange(start, end, step)
y = w * (x + bias)  # Linear regression formula (manual)
print(len(x), len(y))  # 50 50

# Train-test split (manual)
train_split = int(0.8 * len(x))
x_train, y_train = x[:train_split], y[:train_split]
x_test, y_test = x[train_split:], y[train_split:]

print(len(x_train), len(y_train), len(y_test), len(y_test))  # 40 40 10 10


# Visualize data.
def plot(train_data, train_labels, test_data, test_labels, prediction):
    plt.figure(figsize=(10, 7))
    plt.scatter(train_data, train_labels, c="blue", s=4, label="Training data")
    plt.scatter(test_data, test_labels, c="red", s=4, label="Testing data")
    if prediction is not None:
        plt.scatter(test_data, prediction, c="green", s=4, label="Prediction")
    plt.legend()
    plt.show()


plot(x_train, y_train, x_test, y_test, None)

# 5 hours in
