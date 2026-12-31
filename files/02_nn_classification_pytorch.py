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
untrain_pred = model_01(x_test.to(device=device))
print(f"\nFirst 10 predictions:\n{untrain_pred[:10]}")
print(f"\nFirst 10 labels:\n{x_test[:10]}")
print(f"Length of test sample: {len(x_test)}, shape: {x_test.shape}")
print(f"Length of prediction: {len(untrain_pred)}, shape: {untrain_pred.shape}")

"""
First 10 predictions:
tensor([[ 0.0563],
        [ 0.0185],
        [ 0.0296],
        [ 0.0643],
        [-0.1700],
        [-0.1915],
        [-0.1397],
        [-0.1894],
        [ 0.0380],
        [ 0.0138]], grad_fn=<SliceBackward0>)

First 10 labels:
tensor([[-0.3752,  0.6827],
        [ 0.0154,  0.9600],
        [-0.7028, -0.3147],
        [-0.2853,  0.9664],
        [ 0.4024, -0.7438],
        [ 0.6323, -0.5711],
        [ 0.8561,  0.5499],
        [ 1.0034,  0.1903],
        [-0.7489, -0.2951],
        [ 0.0538,  0.9739]])
Length of test sample: 200, shape: torch.Size([200, 2])
Length of prediction: 200, shape: torch.Size([200, 1])"""
