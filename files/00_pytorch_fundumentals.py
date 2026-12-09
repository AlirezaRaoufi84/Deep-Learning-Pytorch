import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# creating tensors

# scalar
scalar = torch.tensor(7)
print(scalar.ndim, scalar.shape)

# vector
vector = torch.tensor([7, 7])
print(vector.ndim, vector.shape)

# MATRIX
MATRIX = torch.tensor([[7, 8], [9, 10]])
print(MATRIX.ndim, MATRIX.shape)

# TENSOR
TENSOR = torch.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]])
print(TENSOR.ndim, TENSOR.shape)
