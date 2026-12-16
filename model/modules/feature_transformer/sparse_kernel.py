from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def is_triton_sparse_available(tensor: torch.Tensor) -> bool:
    return bool(TRITON_AVAILABLE and tensor.is_cuda)


if TRITON_AVAILABLE:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_D": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=2),
        ],
        key=["ft_dim"],
    )
    @triton.jit
    def _sparse_linear_fwd_kernel(
        indices_ptr,
        offsets_ptr,
        weight_ptr,
        bias_ptr,
        sample_w_ptr,
        out_ptr,
        batch_size: tl.int32,
        total_nnz: tl.int32,
        ft_dim: tl.int32,
        stride_w: tl.int64,
        stride_o: tl.int64,
        HAS_BIAS: tl.constexpr,
        HAS_SAMPLE_W: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_b >= batch_size:
            return

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < ft_dim

        if HAS_BIAS:
            acc = tl.load(bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        else:
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        start = tl.load(offsets_ptr + pid_b).to(tl.int32)
        next_b = pid_b + 1
        end = tl.load(offsets_ptr + next_b, mask=next_b < batch_size, other=total_nnz).to(tl.int32)

        for k in range(start, end):
            feat_idx = tl.load(indices_ptr + k).to(tl.int64)
            w_row = tl.load(weight_ptr + feat_idx * stride_w + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_SAMPLE_W:
                sw = tl.load(sample_w_ptr + k).to(tl.float32)
                acc += w_row * sw
            else:
                acc += w_row

        tl.store(out_ptr + pid_b.to(tl.int64) * stride_o + d_offs, acc.to(out_ptr.dtype.element_ty), mask=d_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_D": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=2),
        ],
        key=["ft_dim"],
    )
    @triton.jit
    def _sparse_linear_bwd_w_kernel(
        indices_ptr,
        offsets_ptr,
        sample_w_ptr,
        grad_out_ptr,
        grad_w_ptr,
        batch_size: tl.int32,
        total_nnz: tl.int32,
        ft_dim: tl.int32,
        stride_go: tl.int64,
        stride_gw: tl.int64,
        HAS_SAMPLE_W: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_b >= batch_size:
            return

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < ft_dim

        go = tl.load(grad_out_ptr + pid_b.to(tl.int64) * stride_go + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        start = tl.load(offsets_ptr + pid_b).to(tl.int32)
        next_b = pid_b + 1
        end = tl.load(offsets_ptr + next_b, mask=next_b < batch_size, other=total_nnz).to(tl.int32)

        for k in range(start, end):
            feat_idx = tl.load(indices_ptr + k).to(tl.int64)
            if HAS_SAMPLE_W:
                sw = tl.load(sample_w_ptr + k).to(tl.float32)
                tl.atomic_add(grad_w_ptr + feat_idx * stride_gw + d_offs, go * sw, mask=d_mask)
            else:
                tl.atomic_add(grad_w_ptr + feat_idx * stride_gw + d_offs, go, mask=d_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_D": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=2),
        ],
        key=["ft_dim"],
    )
    @triton.jit
    def _dual_sparse_linear_fwd_kernel(
        stm_indices_ptr,
        stm_offsets_ptr,
        nstm_indices_ptr,
        nstm_offsets_ptr,
        weight_ptr,
        bias_ptr,
        out_stm_ptr,
        out_nstm_ptr,
        batch_size: tl.int32,
        stm_nnz: tl.int32,
        nstm_nnz: tl.int32,
        ft_dim: tl.int32,
        stride_w: tl.int64,
        stride_o: tl.int64,
        HAS_BIAS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_p = tl.program_id(2)
        if pid_b >= batch_size:
            return

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < ft_dim

        if HAS_BIAS:
            acc = tl.load(bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        else:
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        is_stm = pid_p == 0
        next_b = pid_b + 1
        if is_stm:
            start = tl.load(stm_offsets_ptr + pid_b).to(tl.int32)
            end = tl.load(stm_offsets_ptr + next_b, mask=next_b < batch_size, other=stm_nnz).to(tl.int32)
            for k in range(start, end):
                feat_idx = tl.load(stm_indices_ptr + k).to(tl.int64)
                acc += tl.load(weight_ptr + feat_idx * stride_w + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(
                out_stm_ptr + pid_b.to(tl.int64) * stride_o + d_offs,
                acc.to(out_stm_ptr.dtype.element_ty),
                mask=d_mask,
            )
        else:
            start = tl.load(nstm_offsets_ptr + pid_b).to(tl.int32)
            end = tl.load(nstm_offsets_ptr + next_b, mask=next_b < batch_size, other=nstm_nnz).to(tl.int32)
            for k in range(start, end):
                feat_idx = tl.load(nstm_indices_ptr + k).to(tl.int64)
                acc += tl.load(weight_ptr + feat_idx * stride_w + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(
                out_nstm_ptr + pid_b.to(tl.int64) * stride_o + d_offs,
                acc.to(out_nstm_ptr.dtype.element_ty),
                mask=d_mask,
            )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_D": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=2),
        ],
        key=["ft_dim"],
    )
    @triton.jit
    def _dual_sparse_linear_bwd_w_kernel(
        stm_indices_ptr,
        stm_offsets_ptr,
        nstm_indices_ptr,
        nstm_offsets_ptr,
        grad_stm_ptr,
        grad_nstm_ptr,
        grad_w_ptr,
        batch_size: tl.int32,
        stm_nnz: tl.int32,
        nstm_nnz: tl.int32,
        ft_dim: tl.int32,
        stride_go: tl.int64,
        stride_gw: tl.int64,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_p = tl.program_id(2)
        if pid_b >= batch_size:
            return

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < ft_dim

        next_b = pid_b + 1
        if pid_p == 0:
            go = tl.load(grad_stm_ptr + pid_b.to(tl.int64) * stride_go + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            start = tl.load(stm_offsets_ptr + pid_b).to(tl.int32)
            end = tl.load(stm_offsets_ptr + next_b, mask=next_b < batch_size, other=stm_nnz).to(tl.int32)
            for k in range(start, end):
                feat_idx = tl.load(stm_indices_ptr + k).to(tl.int64)
                tl.atomic_add(grad_w_ptr + feat_idx * stride_gw + d_offs, go, mask=d_mask)
        else:
            go = tl.load(grad_nstm_ptr + pid_b.to(tl.int64) * stride_go + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            start = tl.load(nstm_offsets_ptr + pid_b).to(tl.int32)
            end = tl.load(nstm_offsets_ptr + next_b, mask=next_b < batch_size, other=nstm_nnz).to(tl.int32)
            for k in range(start, end):
                feat_idx = tl.load(nstm_indices_ptr + k).to(tl.int64)
                tl.atomic_add(grad_w_ptr + feat_idx * stride_gw + d_offs, go, mask=d_mask)


class _TritonSparseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        per_sample_weights: Optional[torch.Tensor],
    ) -> torch.Tensor:
        indices = indices.contiguous()
        offsets = offsets.contiguous()
        weight_c = weight.contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else weight_c
        has_sw = per_sample_weights is not None
        sw_c = per_sample_weights.contiguous() if has_sw else weight_c

        batch_size = int(offsets.numel())
        total_nnz = int(indices.numel())
        ft_dim = int(weight_c.shape[1])

        out_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else weight_c.dtype
        out = torch.empty((batch_size, ft_dim), device=weight_c.device, dtype=out_dtype)

        if batch_size > 0:
            grid = lambda meta: (batch_size, triton.cdiv(ft_dim, meta["BLOCK_D"]))
            _sparse_linear_fwd_kernel[grid](
                indices,
                offsets,
                weight_c,
                bias_c,
                sw_c,
                out,
                batch_size,
                total_nnz,
                ft_dim,
                weight_c.stride(0),
                out.stride(0),
                HAS_BIAS=has_bias,
                HAS_SAMPLE_W=has_sw,
            )

        ctx.save_for_backward(
            indices,
            offsets,
            weight_c if (has_sw and per_sample_weights.requires_grad) else torch.empty(0, device=weight_c.device),
            sw_c if has_sw else torch.empty(0, device=weight_c.device),
        )
        ctx.weight_shape = weight_c.shape
        ctx.weight_dtype = weight_c.dtype
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias_c.dtype if has_bias else weight_c.dtype
        ctx.has_sw = has_sw
        ctx.sw_requires_grad = bool(has_sw and per_sample_weights.requires_grad)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        indices, offsets, saved_w, saved_sw = ctx.saved_tensors
        grad_out = grad_out.contiguous()

        batch_size = int(offsets.numel())
        total_nnz = int(indices.numel())
        ft_dim = int(ctx.weight_shape[1])

        grad_weight = None
        if ctx.needs_input_grad[2]:
            grad_w_fp32 = torch.zeros(ctx.weight_shape, device=grad_out.device, dtype=torch.float32)
            if batch_size > 0 and total_nnz > 0:
                grid = lambda meta: (batch_size, triton.cdiv(ft_dim, meta["BLOCK_D"]))
                _sparse_linear_bwd_w_kernel[grid](
                    indices,
                    offsets,
                    saved_sw if ctx.has_sw else grad_w_fp32,
                    grad_out,
                    grad_w_fp32,
                    batch_size,
                    total_nnz,
                    ft_dim,
                    grad_out.stride(0),
                    grad_w_fp32.stride(0),
                    HAS_SAMPLE_W=ctx.has_sw,
                )
            grad_weight = grad_w_fp32 if ctx.weight_dtype == torch.float32 else grad_w_fp32.to(ctx.weight_dtype)

        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            grad_bias = grad_out.float().sum(dim=0).to(ctx.bias_dtype)

        grad_sw = None
        if ctx.sw_requires_grad and ctx.needs_input_grad[4]:
            if total_nnz > 0:
                ends = torch.empty_like(offsets)
                if batch_size > 1:
                    ends[:-1] = offsets[1:]
                ends[-1] = total_nnz
                bag_ids = torch.repeat_interleave(
                    torch.arange(batch_size, device=offsets.device, dtype=torch.long),
                    (ends - offsets).to(torch.long),
                )
                w_sel = saved_w.index_select(0, indices.to(torch.long)).float()
                go_sel = grad_out.index_select(0, bag_ids).float()
                grad_sw = (w_sel * go_sel).sum(dim=1).to(saved_sw.dtype)
            else:
                grad_sw = torch.empty(0, device=grad_out.device, dtype=saved_sw.dtype)

        return None, None, grad_weight, grad_bias, grad_sw


class _TritonDualSparseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        stm_indices: torch.Tensor,
        stm_offsets: torch.Tensor,
        nstm_indices: torch.Tensor,
        nstm_offsets: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stm_indices = stm_indices.contiguous()
        stm_offsets = stm_offsets.contiguous()
        nstm_indices = nstm_indices.contiguous()
        nstm_offsets = nstm_offsets.contiguous()
        weight_c = weight.contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else weight_c

        batch_size = int(stm_offsets.numel())
        stm_nnz = int(stm_indices.numel())
        nstm_nnz = int(nstm_indices.numel())
        ft_dim = int(weight_c.shape[1])

        out_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else weight_c.dtype
        out_stm = torch.empty((batch_size, ft_dim), device=weight_c.device, dtype=out_dtype)
        out_nstm = torch.empty((batch_size, ft_dim), device=weight_c.device, dtype=out_dtype)

        if batch_size > 0:
            grid = lambda meta: (batch_size, triton.cdiv(ft_dim, meta["BLOCK_D"]), 2)
            _dual_sparse_linear_fwd_kernel[grid](
                stm_indices,
                stm_offsets,
                nstm_indices,
                nstm_offsets,
                weight_c,
                bias_c,
                out_stm,
                out_nstm,
                batch_size,
                stm_nnz,
                nstm_nnz,
                ft_dim,
                weight_c.stride(0),
                out_stm.stride(0),
                HAS_BIAS=has_bias,
            )

        ctx.save_for_backward(stm_indices, stm_offsets, nstm_indices, nstm_offsets)
        ctx.weight_shape = weight_c.shape
        ctx.weight_dtype = weight_c.dtype
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias_c.dtype if has_bias else weight_c.dtype
        return out_stm, out_nstm

    @staticmethod
    def backward(ctx, grad_stm: torch.Tensor, grad_nstm: torch.Tensor):
        stm_indices, stm_offsets, nstm_indices, nstm_offsets = ctx.saved_tensors
        grad_stm = grad_stm.contiguous()
        grad_nstm = grad_nstm.contiguous()

        batch_size = int(stm_offsets.numel())
        stm_nnz = int(stm_indices.numel())
        nstm_nnz = int(nstm_indices.numel())
        ft_dim = int(ctx.weight_shape[1])

        grad_weight = None
        if ctx.needs_input_grad[4]:
            grad_w_fp32 = torch.zeros(ctx.weight_shape, device=grad_stm.device, dtype=torch.float32)
            if batch_size > 0 and (stm_nnz > 0 or nstm_nnz > 0):
                grid = lambda meta: (batch_size, triton.cdiv(ft_dim, meta["BLOCK_D"]), 2)
                _dual_sparse_linear_bwd_w_kernel[grid](
                    stm_indices,
                    stm_offsets,
                    nstm_indices,
                    nstm_offsets,
                    grad_stm,
                    grad_nstm,
                    grad_w_fp32,
                    batch_size,
                    stm_nnz,
                    nstm_nnz,
                    ft_dim,
                    grad_stm.stride(0),
                    grad_w_fp32.stride(0),
                )
            grad_weight = grad_w_fp32 if ctx.weight_dtype == torch.float32 else grad_w_fp32.to(ctx.weight_dtype)

        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[5]:
            grad_bias = (grad_stm.float().sum(dim=0) + grad_nstm.float().sum(dim=0)).to(ctx.bias_dtype)

        return None, None, None, None, grad_weight, grad_bias


def _fallback_sparse_linear(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    per_sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    acc = F.embedding_bag(
        indices,
        weight,
        offsets=offsets,
        mode="sum",
        per_sample_weights=per_sample_weights,
        sparse=False,
    )
    if bias is not None:
        acc = acc + bias
    return acc


def fused_sparse_linear(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    per_sample_weights: Optional[torch.Tensor] = None,
    use_triton: bool = True,
) -> torch.Tensor:
    if use_triton and is_triton_sparse_available(weight):
        return _TritonSparseLinearFn.apply(indices, offsets, weight, bias, per_sample_weights)
    return _fallback_sparse_linear(indices, offsets, weight, bias, per_sample_weights)


def fused_dual_sparse_linear(
    stm_indices: torch.Tensor,
    stm_offsets: torch.Tensor,
    nstm_indices: torch.Tensor,
    nstm_offsets: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stm_weights: Optional[torch.Tensor] = None,
    nstm_weights: Optional[torch.Tensor] = None,
    use_triton: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_triton and is_triton_sparse_available(weight) and stm_weights is None and nstm_weights is None:
        return _TritonDualSparseLinearFn.apply(
            stm_indices,
            stm_offsets,
            nstm_indices,
            nstm_offsets,
            weight,
            bias,
        )
    acc_stm = fused_sparse_linear(
        stm_indices, stm_offsets, weight, bias, per_sample_weights=stm_weights, use_triton=use_triton
    )
    acc_nstm = fused_sparse_linear(
        nstm_indices, nstm_offsets, weight, bias, per_sample_weights=nstm_weights, use_triton=use_triton
    )
    return acc_stm, acc_nstm


__all__ = [
    "TRITON_AVAILABLE",
    "is_triton_sparse_available",
    "fused_sparse_linear",
    "fused_dual_sparse_linear",
]
