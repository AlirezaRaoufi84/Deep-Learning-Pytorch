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


# tensor datatypes

float_32_tens = torch.tensor(
    [3.0, 6.0, 9.0],
    dtype=None,  # What the data-type of the tensor is (e.g. float32 or float16)
    device=None,  # What device the tensor will run on (e.g. cuda or cpu or gpu)
    requires_grad=False,
)  # show if we want python to track the gradiant operations.


print(float_32_tens.dtype)  # torch.float32

# Changing the tensor data type
float_16_tens = float_32_tens.type(
    torch.float16
)  # tensor([3., 6., 9.], dtype=torch.float16)

# getting info from a tensor
some_tens = torch.rand(3, 4)
print(
    f"some_tens data-type is : {some_tens.dtype}\nits {some_tens.shape} tensor\nit also runs on {some_tens.device}"
)

# Manipulating tensors (tensor operators)

tensor = torch.tensor([1, 2, 3])
tensor + 10  # torch.add(tensor , 10) out:tensor([11, 12, 13])
tensor * 10  # torch.mul(tensor , 10) out:tensor([10, 20, 30])
tensor - 10  # torch.subtract(tensor , 10) out:tensor([-9, -8, -7])

# Matrix Multiplication (dot product)
matrix_mul = torch.matmul(tensor, tensor)  # 14
# manual : 1*1 + 2*2 + 3*3 =  14
normal_mul = torch.mul(tensor, tensor)  # tensor([1, 4, 9])
# manual = [1*1 , 2*2 , 3*3] = ([1,4,9])

""" torch.matmul(torch.rand(3,2) , torch.rand(3,2)) 
most common error won`t work

torch.matmul(torch.rand(3,2) , torch.rand(2,3)) 
correct form will work
 """
tensorA = torch.rand(3, 2)
tensorB = torch.rand(3, 2)

mm_tensor = torch.mm(tensorA, tensorB)  # error
mm_tensor = torch.mm(tensorA, tensorB.T)  # to fix we use T as in transpose

# Tensor aggregation
x = torch.arange(1, 101, 17)
x.dtype  # torch.int64
x.min()  # 1 , => torch.min(x)
x.max()  # 86 => torch.max(x)
x.mean()  # error Because of the data type to fix we should Change it to a floating data type.
x.type(torch.float32).mean()  # fixed (43.5000)
x.sum()  # 261 => torch.sum(x)
x.std()  # error again =>
x.type(torch.float32).std()  # fixed (31.8041) => torch.std(x)

# To know in what index the min or max is, we should use `argmin() or argmax()`.
x.argmax()  # index 5 => 86
x.argmin()  # index 0 => 1

# Reshaping, stacking, squeezing, and unsqueezing tensors

x = torch.arange(1, 11)
x_reshaped = torch.reshape(x, (5, 2))
print(x, "\n", x_reshaped)
"""
tensor([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10]) => x
tensor([[ 1,  2],
        [ 3,  4],
        [ 5,  6],
        [ 7,  8],
        [ 9, 10]]) => x_reshaped
        """
x_stacked = torch.stack((x, x, x, x, x), dim=0)
"""
tensor([[ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10],
        [ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10],
        [ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10],
        [ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10],
        [ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10]]) => x_stacked
        """
x_unsqueeze = torch.unsqueeze(x, dim=0)  # adds an extra dim
x_squeeze = torch.squeeze(x)  # removes all single dims

print(
    f"the original shape of x is {x.shape} but with unsqueeze method will be {x_unsqueeze.shape}.\nusing squeeze will set the shape to {x_squeeze.shape}"
)

"""
the original shape of x is torch.Size([10]) but with unsqueeze method will be torch.Size([1, 10]).
using squeeze will set the shape to torch.Size([10])
"""
x = torch.randn([2, 3, 5])
x_permute = torch.permute(x, dims=[2, 0, 1])
print(x.shape, x_permute.shape)  # (torch.Size([2, 3, 5]), torch.Size([5, 2, 3]))

# Permute will rearrange the size and shape in the tensor input the way we want.

# tensor indexing (it`s the same as numpy`)
x = torch.arange(1, 10).reshape([1, 3, 3])

print(x[0][0])  # tensor([1, 2, 3])
print(x[0][2][1])  # tensor(8)
print(x[1][0][0])  # error; becuse we have [1][3][3] shape
print(x[0][1][-1])  # tensor(6); we can use -1 just like normal python

print(x[:, :, 0])  # tensor([[1, 4, 7]]); all dims only index 0
print(x[:, 1, :])  # tensor([[4, 5, 6]]); all dims index 1 list all elements
print(x[:, -1])  # tensor([[7, 8, 9]]); all index last element
print(x[:, :, -1])  # tensor([[3, 6, 9]]); all dims all lists the last element

# tensor & Numpy
array = np.arange(1.0, 11.0)
tensor = torch.from_numpy(array).type(torch.float32)
print(array.dtype, tensor.dtype)  # (dtype('float64'), torch.float32)
# numpy defult dtype: float62 & tensor defult dtype: float32
# numpy to tensor
tensor = torch.ones([3, 2])
tensor_to_numpy = tensor.numpy()
print(
    f"our tensor var :{tensor.__class__} and data type :{tensor.dtype}\nour tensor_to_numpy var:{tensor_to_numpy.__class__} and data type :{tensor_to_numpy.dtype}"
)
"""our tensor var :<class 'torch.Tensor'> and data type :torch.float32
our tensor_to_numpy var:<class 'numpy.ndarray'> and data type :float32"""

# Reproducbility

random_tensA = torch.rand(3, 3)
random_tensB = torch.rand(3, 3)
print(random_tensA == random_tensB)
"""
tensor([[False, False, False],
        [False, False, False],
        [False, False, False]])
"""
# adding a random seed
random_seed = 42  # 42 is a common one
torch.manual_seed(random_seed)
random_tensD = torch.rand(3, 3)

torch.manual_seed(random_seed)
random_tensC = torch.rand(3, 3)
print(random_tensC == random_tensD)
"""
tensor([[True, True, True],
        [True, True, True],
        [True, True, True]])
        """
device = "cuda" if torch.cuda.is_available() else "cpu"  # we run on cpu

# move tensors to gpu (if possible)
tensor = torch.rand(3, 4)
tensor_to_gpu = tensor.to(device)
print(
    tensor.device, tensor_to_gpu.device
)  # cpu cpu ; we have not installed cuda loacally yet

# If a tensor is on GPU, we can't use NumPy on it so to run it back on CPU :

tensor_to_cpu = tensor_to_gpu.cpu().numpy()
print(tensor_to_gpu)
"""
[[0.13318592 0.9345981  0.59357965 0.86940444]
 [0.5677153  0.74109405 0.4294045  0.8854429 ]
 [0.57390445 0.26658005 0.62744915 0.26963168]]
 """
# End of PyTorch Fundamentals

# Some exercises to summarize this section.
random_tens = torch.rand(7, 7)
random_tens = torch.mm(random_tens, torch.rand(1, 7).T)

random_seed = 0
torch.manual_seed(random_seed)
random_tensB = torch.rand(7, 7)
random_tensB = torch.mm(random_tensB, torch.rand(1, 7).T)

print(
    f"The minimum value of this variable is :{random_tensB.min().item():.3f} and it`s index is {random_tensB.argmin()}\nThe maximum value of this variable is :{random_tensB.max().item():.3f} and it`s index is {random_tensB.argmax()}\nIt runs on {random_tensB.device}"
)
"""
The minimum value of this variable is :1.707 and it`s index is 4
The maximum value of this variable is :3.048 and it`s index is 3
It runs on cpu
"""
random_tens = torch.rand([1, 1, 10])
random_tens.shape  # torch.Size([1, 1, 10])
random_tens = random_tens.squeeze()
random_tens.shape  # torch.Size([10])
