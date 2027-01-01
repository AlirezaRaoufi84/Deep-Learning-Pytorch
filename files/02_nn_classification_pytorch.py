# Neural network classification with PyTorch.

import torch
from torch import nn  # Neutral network
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_circles

n_sample = 1000
x, y = make_circles(n_samples=n_sample, random_state=42, noise=0.03)
print(len(x), len(y))  # 1000 1000

df = pd.DataFrame({"X1": x[:, 0], "X2": x[:, 1], "Label": y})

df.head(5)

# Visualize.
plt.scatter(x=x[:, 0], y=x[:, 1], c=y)

# getting data ready
x.shape, y.shape  #  (1000, 2) , (1000,)
x = torch.from_numpy(x).type(torch.float)
y = torch.from_numpy(y).type(torch.float)
print(type(x), x.dtype, y.dtype)  # <class 'torch.Tensor'> torch.float32 torch.float32

x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=42, test_size=0.2
)  # 0.2 => 20% of data for testing
print(len(x_train), len(x_test), len(y_train), len(y_test))  # 800 200 800 200

# build the model
device = "cuda" if torch.cuda.is_available() else "cpu"


class circleModel(nn.Module):
    def __init__(self):
        super().__init__()
        # We now create two `nn.linear` layers capable of handling the shapes of our data
        self.layer1 = nn.Linear(in_features=2, out_features=8)
        self.layer2 = nn.Linear(in_features=8, out_features=1)

    # it's time for the forward method.
    def forward(self, x):
        return self.layer2(self.layer1(x))


model_01 = circleModel().to(device=device)

# rebuilding the model above using 'nn.sequential()'
model_01 = nn.Sequential(
    nn.Linear(in_features=2, out_features=8), nn.Linear(in_features=8, out_features=1)
).to(device=device)

"""
Sequential(
  (0): Linear(in_features=2, out_features=8, bias=True)
  (1): Linear(in_features=8, out_features=1, bias=True)
)"""

### if I want to have more control over our subclasses and nn structure => nn.Module()
### if I`m building an strait-forward nn => nn.Sequential() `
## we also can merge them to solve special needs.

model_01.state_dict()

# make prediction
with torch.inference_mode():
    untrain_pred = model_01(x_test.to(device=device))
print(f"Length of test sample: {len(x_test)}, shape: {x_test.shape}")
print(f"Length of prediction: {len(untrain_pred)}, shape: {untrain_pred.shape}")
print(f"\nFirst 10 predictions:\n{torch.round(untrain_pred[:10])}")
print(f"\nFirst 10 labels:\n{y_test[:10]}")

# set up loss function & optimizer
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(params=model_01.parameters(), lr=0.01)


# calculate accuracy (manual)
def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc


model_01.eval()
with torch.inference_mode():
    y_logits = model_01(x_test)
# turn model logits to prediction Probabilities
y_pred_probs = torch.sigmoid(y_logits)
# now we can round it to make our prediction the same look as our real y
y_pred = torch.round(y_pred_probs)

# in full (one line)
y_pred_labels = torch.round(torch.sigmoid(model_01(x_test)))

# check for equality
print(torch.eq(y_pred_labels.squeeze(), y_pred_labels.squeeze()))
y_pred.squeeze()

# Building a training and testing loop
torch.manual_seed(42)
epochs = 150  # number of epochs
# set data to wanted device
x_train, y_train, x_test, y_test = (
    x_train.to(device=device),
    y_train.to(device=device),
    x_test.to(device=device),
    y_test.to(device=device),
)

# train and evaluation loop
for epoch in range(epochs):
    model_01.train()
    # forward pass
    y_logits = model_01(x_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))
    # calculatethe loss & accuracy
    loss = loss_fn(y_logits, y_train)
    acc = accuracy_fn(y_true=y_train, y_pred=y_pred)
    # Optimize zero grad.
    optimizer.zero_grad()
    # loss backwards
    loss.backward()
    # optimizer step (sgd)
    optimizer.step()

    # Testing

    model_01.eval()
    with torch.inference_mode():
        test_logit = model_01(x_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logit))

        test_loss = loss_fn(test_logit, y_test)
        test_acc = accuracy_fn(y_true=y_test, y_pred=test_pred)

        if epoch % 15 == 0:
            print(
                f"Epoch: {epoch} = Loss: {loss:.5f}, Accuracy: {acc:.2f}% & Test loos: {test_loss:.5f}, Test accuracy {test_acc:.2f}%"
            )

## we see our model is not learning anything
## so the best step now is to visualize our data

# 11:06 hours in
