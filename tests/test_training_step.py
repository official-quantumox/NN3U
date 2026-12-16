from __future__ import annotations

import pytest


def test_multihead_forward_backward_and_head_freeze() -> None:
    torch = pytest.importorskip("torch")
    from model.config import NN3UConfig
    from model.losses.wdl_cb import WDLCentiboardLoss
    from model.nn3u import NN3UNet
    from model.optimizers.lr_scheduler import WarmupLRScheduler
    from model.optimizers.ranger import build_optimizer

    torch.manual_seed(7)
    cfg = NN3UConfig()
    net = NN3UNet(cfg, qat_enabled=True)
    net.freeze_heads([0])

    crit = WDLCentiboardLoss(cfg)
    opt = build_optimizer(net.param_groups(), cfg.optimizer)
    sched = WarmupLRScheduler(opt, total_steps=10, warmup_steps=2)

    stm_idx = torch.tensor([0, 5, 2024, 81, 90, 2033, 337, 350, 2049], dtype=torch.long)
    stm_off = torch.tensor([0, 3, 6], dtype=torch.long)
    nstm_idx = torch.tensor([1, 6, 2025, 82, 91, 2034, 338, 351, 2050], dtype=torch.long)
    nstm_off = torch.tensor([0, 3, 6], dtype=torch.long)
    grid_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    target_cb = torch.tensor([40.0, -30.0, 120.0], dtype=torch.float32)
    target_wdl = torch.tensor([1.0, 0.5, 1.0], dtype=torch.float32)

    w0_before = net.head.l1.weight[0].detach().clone()
    pred = net(stm_idx, stm_off, nstm_idx, nstm_off, grid_ids)
    assert pred.shape == (3,)
    loss, metrics = crit(pred, target_cb, target_wdl, grid_ids)
    assert "loss_3x3" in metrics and "loss_4x4" in metrics and "loss_5x5" in metrics

    opt.zero_grad(set_to_none=True)
    loss.backward()
    net.apply_head_freeze_mask_()
    assert torch.all(net.head.l1.weight.grad[0] == 0.0)
    opt.step()
    net.restore_frozen_heads_()
    net.clip_weights_()
    lr = sched.step()
    assert lr > 0.0
    assert torch.equal(net.head.l1.weight[0].detach(), w0_before)
