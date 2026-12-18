# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
    including_emulation=False
):
    pytest.skip("Test requires CUDA with native BF16", allow_module_level=True)

import triton
import triton.language as tl

from torchao.prototype.moe_training.ep import permute as permute_module
from torchao.prototype.moe_training.ep.permute import (
    _permute_matrix_offsets,
    permute_and_pad,
)


@triton.jit
def _matrix_offsets_for_test(rows_ptr, cols_ptr, offsets_ptr, width: tl.constexpr):
    r = tl.arange(0, 4)
    c = tl.arange(0, 2)
    rows = tl.load(rows_ptr + r)
    cols = tl.load(cols_ptr + c)
    offsets = _permute_matrix_offsets(rows, cols, width)
    tl.store(offsets_ptr + r[:, None] * 2 + c[None, :], offsets)


def test_bf16_permute_backward_offsets_are_int64():
    width = 2880
    rows = torch.tensor(
        [0, (2**31 - 1) // width, 2**31 // width + 1, 2**32 // width + 1],
        dtype=torch.int32,
        device="cuda",
    )
    cols = torch.tensor([0, width - 1], dtype=torch.int32, device="cuda")
    offsets = torch.empty(4, 2, dtype=torch.int64, device="cuda")
    _matrix_offsets_for_test[(1,)](rows, cols, offsets, width)
    torch.testing.assert_close(offsets, rows[:, None].long() * width + cols[None, :])


@pytest.mark.parametrize(
    ("counts", "strided_grad"),
    [([3, 0, 2, 0], True), ([16, 16, 16, 16], False), ([0, 0, 0, 0], False)],
    ids=("strided-with-empty-expert", "aligned-experts", "no-real-rows"),
)
def test_bf16_permute_triton_backward(counts, strided_grad, monkeypatch):
    ep_degree, local_experts, alignment, width = 2, 2, 32, 129
    counts = torch.tensor(counts, device="cuda", dtype=torch.int32)
    rows = int(counts.sum())
    eager_input = torch.randn(
        rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    triton_input = eager_input.detach().requires_grad_(True)
    args = (counts, ep_degree, local_experts, alignment)
    eager = permute_and_pad(eager_input, *args)
    triton = permute_and_pad(triton_input, *args, use_triton_for_bwd=True)
    assert eager[0] == triton[0]
    torch.testing.assert_close(eager[1:], triton[1:], rtol=0, atol=0)

    indices = eager[2]
    assert (indices == -1).sum() > 1
    torch.testing.assert_close(
        indices[indices >= 0].sort().values,
        torch.arange(rows, dtype=indices.dtype, device=indices.device),
    )
    grad = torch.randn(width, indices.numel(), device="cuda", dtype=eager_input.dtype).T
    if not strided_grad:
        grad = grad.contiguous()

    original_backward = permute_module._triton_permute_bwd
    launches = []

    def record_backward(grad, indices, rows, cols):
        assert grad.is_contiguous()
        launches.append((rows, cols))
        return original_backward(grad, indices, rows, cols)

    monkeypatch.setattr(permute_module, "_triton_permute_bwd", record_backward)
    (expected,) = torch.autograd.grad(eager[1], eager_input, grad)
    assert not launches
    (actual,) = torch.autograd.grad(triton[1], triton_input, grad)
    assert launches == [(rows, width)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bf16_permute_backward_preserves_repeated_topk_gradients():
    source = torch.ones(4, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    topk_rows = torch.tensor([2, 0, 2, 3, 2, 0], device="cuda")
    counts = torch.tensor([2, 1, 1, 2], device="cuda", dtype=torch.int32)
    routed = source[topk_rows]
    _, permuted, indices, _, _ = permute_and_pad(
        routed, counts, 2, 2, 32, use_triton_for_bwd=True
    )
    grad = torch.full_like(permuted, 97)
    grad[indices >= 0] = 1
    (source_grad,) = torch.autograd.grad(permuted, source, grad)
    expected = source.new_tensor([2, 0, 3, 1]).unsqueeze(1).expand_as(source)
    torch.testing.assert_close(source_grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "padding", [[], [-1, 2, 2]], ids=("no-padding", "padding-alias")
)
def test_bf16_padded_gather_backward_with_or_without_padding(padding):
    x = torch.ones(2, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([1, 0] + padding, device="cuda", dtype=torch.int32)
    output = permute_module._PermuteWithPadding.apply(x, indices)
    grad_output = torch.arange(indices.numel(), device="cuda", dtype=x.dtype)
    grad_output = grad_output.unsqueeze(1).expand_as(output)
    (actual,) = torch.autograd.grad(output, x, grad_output)
    torch.testing.assert_close(actual, grad_output[:2].flip(0), rtol=0, atol=0)


def test_bf16_permute_triton_backward_higher_order(monkeypatch):
    counts = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    rows = torch.randn(3, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def reject_kernel(*args):
        pytest.fail("Differentiable backward must use the eager scatter")

    monkeypatch.setattr(permute_module, "_triton_permute_bwd", reject_kernel)
    higher_grads = []
    for use_triton in (False, True):
        _, output, _, _, _ = permute_and_pad(
            rows, counts, 1, 2, 32, use_triton_for_bwd=use_triton
        )
        grad = torch.ones_like(output, requires_grad=True)
        (grad_rows,) = torch.autograd.grad(output, rows, grad, create_graph=True)
        (grad_grad,) = torch.autograd.grad(grad_rows.sum(), grad)
        higher_grads.append(grad_grad)
    torch.testing.assert_close(*higher_grads, rtol=0, atol=0)
