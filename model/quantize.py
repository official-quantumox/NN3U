from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from model.config import NN3UConfig
from model.nn3u import NN3UNet


@dataclass(frozen=True)
class QuantizedNN3U:
    ft_weight: np.ndarray
    ft_bias: np.ndarray
    l1_weight: np.ndarray
    l1_bias: np.ndarray
    l2_weight: np.ndarray
    l2_bias: np.ndarray
    l3_weight: np.ndarray
    l3_bias: np.ndarray
    out_weight: np.ndarray
    out_bias: np.ndarray
    qa: int
    qb: int
    out_scale: int
    screlu: bool
    use_pairwise_ft: bool
    residual_l2_l3: bool


def _quantize_i16(arr: np.ndarray, scale: int) -> np.ndarray:
    return np.clip(np.rint(arr * float(scale)), -32767, 32767).astype(np.int16)


def _quantize_i8(arr: np.ndarray, scale: int, clip_val: float) -> np.ndarray:
    clamped = np.clip(arr, -clip_val, clip_val)
    return np.clip(np.rint(clamped * float(scale)), -127, 127).astype(np.int8)


def _quantize_i32(arr: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.rint(arr * scale), -2147483647, 2147483647).astype(np.int32)


def quantize_model(model: NN3UNet) -> QuantizedNN3U:
    cfg: NN3UConfig = model.cfg
    qa = cfg.quant.qa
    qb = cfg.quant.qb
    clip_h = cfg.quant.hidden_weight_clip

    ft_w_t, ft_b_t = model.export_coalesced_ft_weights()
    ft_w = _quantize_i16(ft_w_t.cpu().numpy(), qa)
    ft_b = _quantize_i16(ft_b_t.cpu().numpy(), qa)

    l1_w = _quantize_i8(model.head.l1.weight.detach().cpu().numpy(), qb, clip_h)
    l1_b = _quantize_i32(model.head.l1.bias.detach().cpu().numpy(), float(qa * qb))

    l2_w = _quantize_i8(model.head.l2.weight.detach().cpu().numpy(), qb, clip_h)
    l2_b = _quantize_i32(model.head.l2.bias.detach().cpu().numpy(), float(qa * qb))

    l3_w = _quantize_i8(model.head.l3.weight.detach().cpu().numpy(), qb, clip_h)
    l3_b = _quantize_i32(model.head.l3.bias.detach().cpu().numpy(), float(qa * qb))

    out_w = _quantize_i8(model.head.out.weight.detach().cpu().numpy(), qb, clip_h)
    out_b = _quantize_i32(model.head.out.bias.detach().cpu().numpy(), float(qa * qb))

    return QuantizedNN3U(
        ft_weight=np.ascontiguousarray(ft_w),
        ft_bias=np.ascontiguousarray(ft_b),
        l1_weight=np.ascontiguousarray(l1_w),
        l1_bias=np.ascontiguousarray(l1_b),
        l2_weight=np.ascontiguousarray(l2_w),
        l2_bias=np.ascontiguousarray(l2_b),
        l3_weight=np.ascontiguousarray(l3_w),
        l3_bias=np.ascontiguousarray(l3_b),
        out_weight=np.ascontiguousarray(out_w),
        out_bias=np.ascontiguousarray(out_b),
        qa=qa,
        qb=qb,
        out_scale=cfg.quant.out_scale,
        screlu=(cfg.arch.activation == "screlu"),
        use_pairwise_ft=cfg.arch.use_pairwise_ft,
        residual_l2_l3=cfg.arch.residual_l2_l3,
    )


def _act_quant(x_i32: np.ndarray, qa: int, screlu: bool) -> np.ndarray:
    c = np.clip(x_i32, 0, qa)
    if screlu:
        return (c * c) // qa
    return c


def quantized_eval_cb(
    qnet: QuantizedNN3U,
    stm_indices: Sequence[int],
    nstm_indices: Sequence[int],
    grid_id: int,
) -> float:
    qa = qnet.qa
    qb = qnet.qb

    acc_stm = qnet.ft_bias.astype(np.int32).copy()
    for idx in stm_indices:
        if 0 <= idx < qnet.ft_weight.shape[0]:
            acc_stm += qnet.ft_weight[idx].astype(np.int32)

    acc_nstm = qnet.ft_bias.astype(np.int32).copy()
    for idx in nstm_indices:
        if 0 <= idx < qnet.ft_weight.shape[0]:
            acc_nstm += qnet.ft_weight[idx].astype(np.int32)

    if qnet.use_pairwise_ft:
        half = acc_stm.shape[0] // 2
        s_a = _act_quant(acc_stm[:half], qa, qnet.screlu)
        s_b = np.clip(acc_stm[half:], 0, qa)
        n_a = _act_quant(acc_nstm[:half], qa, qnet.screlu)
        n_b = np.clip(acc_nstm[half:], 0, qa)
        ft_vec = np.concatenate([(s_a * s_b) // qa, (n_a * n_b) // qa], axis=0)
    else:
        ft_vec = np.concatenate(
            [_act_quant(acc_stm, qa, qnet.screlu), _act_quant(acc_nstm, qa, qnet.screlu)],
            axis=0,
        )

    h1_pre = (qnet.l1_weight[grid_id].astype(np.int32) @ ft_vec + qnet.l1_bias[grid_id]) // qb
    h1 = _act_quant(h1_pre, qa, qnet.screlu)

    h2_pre = (qnet.l2_weight[grid_id].astype(np.int32) @ h1 + qnet.l2_bias[grid_id]) // qb
    h2 = _act_quant(h2_pre, qa, qnet.screlu)

    h3_pre = (qnet.l3_weight[grid_id].astype(np.int32) @ h2 + qnet.l3_bias[grid_id]) // qb
    h3 = _act_quant(h3_pre, qa, qnet.screlu)
    if qnet.residual_l2_l3:
        h3 = h3 + h2

    raw_i32 = int((qnet.out_weight[grid_id].astype(np.int32) @ h3 + qnet.out_bias[grid_id])[0])
    return (float(raw_i32) * float(qnet.out_scale)) / float(qa * qb)
