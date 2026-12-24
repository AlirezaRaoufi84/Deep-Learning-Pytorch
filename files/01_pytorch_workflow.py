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
def plot_pred(train_data, train_labels, test_data, test_labels, prediction):
    plt.figure(figsize=(10, 7))
    plt.scatter(train_data, train_labels, c="blue", s=4, label="Training data")
    plt.scatter(test_data, test_labels, c="red", s=4, label="Testing data")
    if prediction is not None:
        plt.scatter(test_data, prediction, c="green", s=4, label="Prediction")
    plt.legend()
    plt.show()


# testing plot
plot_pred(x_train, y_train, x_test, y_test, None)


# Building model
# Create linear regression model class
class LinearRegressionModel(
    nn.Module
):  # nn.Module : The base class of all neural networks in PyTorch
    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(1, dtype=torch.float))

        self.bias = nn.Parameter(torch.randn(1, dtype=torch.float))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x + self.bias


# Checking the parameters
torch.manual_seed(42)

model_00 = LinearRegressionModel()

print(list(model_00.parameters()))
print(
    model_00.state_dict()
)  # OrderedDict({'weight': tensor([0.3367]), 'bias': tensor([0.1288])})

# Predition
with torch.inference_mode():
    y_preds = model_00(x_test)  # or y_preds = model_00(x_test)
print(y_preds)

plot_pred(x_train, y_train, x_test, y_test, prediction=y_preds)

# Training the model

# Setting up a loss function
mae_loss = torch.nn.L1Loss()
# Setting up an optimizer
optimizer = torch.optim.SGD(
    params=model_00.parameters(), lr=0.01
)  # lr => learning rate

# Building a training loop
epochs = 150
for epoch in range(epochs):
    # set the model to training mode
    model_00.train()
    # 1 Do the forward pass.
    y_preds = model_00(x_train)
    # 2 Calculate the loss.
    loss = mae_loss(y_preds, y_train)
    # 3 Optimize zero grad.
    optimizer.zero_grad()
    # 4 Perform backpropagation.
    loss.backward()
    # 5 Step the optimizer.
    optimizer.step()

    ### Testing
    model_00.eval()  # Set the module in evaluation/testing mode.
    with torch.inference_mode():
        # 1 Do the forward pass.
        test_pred = model_00(x_test)
        # 2 Calculate the loss.
        test_loss = mae_loss(test_pred, y_test)
    # 3 Print out what's happening.
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss} | Test_loss:{test_loss}")
        print(model_00.state_dict())

# Making new predictions and plotting it
with torch.inference_mode():
    y_preds_new = model_00(x_test)
print(y_preds_new)
plot_pred(x_train, y_train, x_test, y_test, prediction=y_preds_new)

print(w, bias)  # 0.7 0.3
print(model_00.state_dict())  # 'weight': tensor([0.6481]), 'bias': tensor([0.2318]

# Saving a model in pytorch.
model_00_save_path = "../models/model_00 PyTorch workflow.pth"
# Saving
torch.save(model_00.state_dict(), model_00_save_path)

# Loading
loaded_model = LinearRegressionModel()
loaded_model.load_state_dict(torch.load(model_00_save_path, weights_only=True))
loaded_model.state_dict()

# Make a prediction with the loaded model. (on random inputs)
loaded_model.eval()
x_new = torch.tensor(torch.rand(10))
with torch.inference_mode():
    predictions = loaded_model(x_new)

plot_pred(x_train, y_train, x_test, y_test, prediction=predictions)

# (on x_test inputs)

with torch.inference_mode():
    predictions = loaded_model(x_test)

plot_pred(x_train, y_train, x_test, y_test, prediction=predictions)

# 8:40 hours in
