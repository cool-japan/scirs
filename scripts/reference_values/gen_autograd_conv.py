#!/usr/bin/env python3
"""Reference values of PyTorch for scirs2-autograd/tests/conv_reference/data.rs.

usage: gen_autograd_conv.py > scirs2-autograd/tests/conv_reference/data.rs   (needs torch)
"""
import math

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)


def values(shape, factor):
    """The same formula is in the test. The square keeps large sums from cancelling."""
    count = math.prod(shape)
    return torch.tensor([math.sin(factor * (i + 1) ** 2) for i in range(count)]).reshape(shape)


def rust(tensor):
    return "&[" + ", ".join(repr(v) for v in tensor.detach().reshape(-1).tolist()) + "]"


print("//! Written by scripts/reference_values/gen_autograd_conv.py with PyTorch", torch.__version__)
print()
def picked(tensor):
    """At most 24 entries, evenly spread, and the sum weighted with `values(shape, 0.37)`."""
    flat = tensor.detach().reshape(-1)
    step = max(1, flat.numel() // 24)
    total = (flat * values([flat.numel()], 0.37)).sum()
    return rust(torch.cat([flat[::step], total.reshape(1)]))


print("/// Convolution, or transposed convolution, of `values(x, 1.3)` with `values(w, 0.9)`; the")
print("/// gradients are those of the sum of the output times `values(output, 0.7)`. Of every array:")
print("/// each entry, or every (length / 24)-th one, and at the end the sum of the entries times")
print("/// `values(length, 0.37)`")
print("pub struct Case {")
for name, kind in (
    ("transposed", "bool"),
    ("x", "&'static [usize]"),
    ("w", "&'static [usize]"),
    ("pad", "usize"),
    ("stride", "usize"),
    ("output_shape", "&'static [usize]"),
    ("output", "&'static [f64]"),
    ("grad_x", "&'static [f64]"),
    ("grad_w", "&'static [f64]"),
):
    print(f"    pub {name}: {kind},")
print("}")
print()
print("pub const CASES: &[Case] = &[")
SMALL = (
    ([1, 1, 2, 2], [1, 1, 2, 2], 0, 1),
    ([1, 2, 3, 3], [2, 3, 2, 2], 0, 1),
    ([2, 2, 3, 3], [2, 1, 3, 3], 1, 2),
    ([1, 2, 2, 3], [2, 2, 3, 2], 0, 2),
    ([2, 2, 2, 3], [2, 2, 2, 3], 0, 1),
    ([2, 3, 4, 2], [3, 1, 2, 2], 1, 1),
    ([3, 2, 3, 4], [2, 2, 3, 3], 1, 3),
)
# the products are of (w[1] * filter) x w[0] and w[0] x image: above 64, and above 256
LARGE = (
    ([2, 20, 9, 9], [20, 8, 3, 3], 0, 1),
    ([1, 70, 9, 8], [70, 8, 3, 3], 1, 2),
    ([1, 257, 16, 17], [257, 29, 3, 3], 1, 1),
)
for transposed in (True, False):
    for xs, ws, pad, stride in SMALL + LARGE:
        if not transposed:
            # the shapes of the other direction: this output is that input
            size = lambda i: (xs[i] - 1) * stride - 2 * pad + ws[i]
            xs = [xs[0], ws[1], size(2), size(3)]
        x = values(xs, 1.3).requires_grad_()
        w = values(ws, 0.9).requires_grad_()
        y = (F.conv_transpose2d if transposed else F.conv2d)(x, w, padding=pad, stride=stride)
        y.backward(values(y.shape, 0.7))
        print(
            f"Case {{ transposed: {str(transposed).lower()}, x: &{xs}, w: &{ws}, pad: {pad}, "
            f"stride: {stride}, output_shape: &{list(y.shape)}, output: {picked(y)}, "
            f"grad_x: {picked(x.grad)}, grad_w: {picked(w.grad)} }},"
        )
print("];")
