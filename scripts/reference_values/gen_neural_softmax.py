#!/usr/bin/env python3
"""Reference values of PyTorch for scirs2-neural/tests/softmax_reference/data.rs.

usage: gen_neural_softmax.py > scirs2-neural/tests/softmax_reference/data.rs   (needs torch)
"""
import math

import torch

torch.set_default_dtype(torch.float64)


def values(count, factor):
    """The same formula is in the test."""
    return torch.tensor([3.0 * math.sin(factor * (i + 1)) for i in range(count)])


def rust(tensor):
    return "&[" + ", ".join(repr(v) for v in tensor.detach().reshape(-1).tolist()) + "]"


print("//! Written by scripts/reference_values/gen_neural_softmax.py with PyTorch", torch.__version__)
print()
print("/// Shape, axis, softmax, gradient with respect to the input")
print("pub type Case = (&'static [usize], usize, &'static [f64], &'static [f64]);")
print()
print("pub const CASES: &[Case] = &[")
for shape in ([5], [2, 3], [3, 2, 4], [2, 3, 1, 4]):
    count = math.prod(shape)
    for axis in range(len(shape)):
        x = values(count, 1.3).reshape(shape).requires_grad_()
        y = torch.softmax(x, axis)
        y.backward(values(count, 0.7).reshape(shape))
        print(f"(&{shape}, {axis}, {rust(y)}, {rust(x.grad)}),")
print("];")

# One layer 2 -> 3 with softmax, mean squared error, 5 steps of gradient descent
w = values(6, 0.9).reshape(2, 3).requires_grad_()
b = values(3, 0.4).requires_grad_()
x = values(8, 1.1).reshape(4, 2)
t = torch.eye(3)[[0, 1, 2, 1]]
losses = []
for _ in range(5):
    loss = ((torch.softmax(x @ w + b, 1) - t) ** 2).mean()
    dw, db = torch.autograd.grad(loss, (w, b))
    losses.append(loss.item())
    with torch.no_grad():
        w -= 0.5 * dw
        b -= 0.5 * db
print()
print("/// A layer 2 -> 3 with softmax: losses of 5 steps, weights and biases after them")
print(f"pub const LOSSES: &[f64] = {rust(torch.tensor(losses))};")
print(f"pub const WEIGHTS: &[f64] = {rust(w)};")
print(f"pub const BIASES: &[f64] = {rust(b)};")
