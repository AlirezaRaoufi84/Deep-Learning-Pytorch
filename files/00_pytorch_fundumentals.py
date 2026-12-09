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
matrix = torch.tensor([[7, 8], [9, 10]])
print(matrix.ndim, matrix.shape)  # 2 , torch.Size([2, 2])


# TENSOR
tensor = torch.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]])
print(tensor.ndim, tensor.shape)  # 3 , torch.Size([1, 3, 3])

# Create Random tensors
random_tens = torch.rand(3, 4)
print(random_tens)
print(random_tens.ndim, random_tens.shape)  # 2 , torch.Size([3, 4])

# image size random tensors be like ..
image_size_tensor = torch.rand(
    size=([3, 244, 244])
)  # Color channel, width, height where color channel is (R,G,B)


# zeros and ones tensor
all_zero_tens = torch.zeros(size=([3, 4]))
""" tensor([
        [0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 0., 0.]])"""

all_ones_tens = torch.ones(size=([3, 4]))
"""tensor([
        [1., 1., 1., 1.],
        [1., 1., 1., 1.],
        [1., 1., 1., 1.]])"""


# Creating a range of tensors and tensors-like
# range
one_to_ten_tens = torch.arange(
    1, 11
)  # tensor([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10])
one_to_ten_odds_tens = torch.arange(1, 11, 2)  # tensor([1, 3, 5, 7, 9])

# tensor-like
one_to_ten_tens_zeros = torch.zeros_like(
    input=one_to_ten_tens
)  # tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
