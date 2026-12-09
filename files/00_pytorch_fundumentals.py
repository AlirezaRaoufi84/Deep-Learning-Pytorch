import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# creating tensors

# scalar
scalar = torch.tensor(7)
print(scalar.ndim, scalar.shape)  # 0 , torch.Size([])

# vector
vector = torch.tensor([7, 7])
print(vector.ndim, vector.shape)  # 1 , torch.Size([2])

# MATRIX
MATRIX = torch.tensor([[7, 8], [9, 10]])
print(MATRIX.ndim, MATRIX.shape)  # 2 , torch.Size([2, 2])


# TENSOR
TENSOR = torch.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]])
print(TENSOR.ndim, TENSOR.shape)  # 3 , torch.Size([1, 3, 3])
