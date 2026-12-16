from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pytest

from model.config import ArchitectureConfig, FeatureConfig, NN3UConfig, TOTAL_GRID_CELLS


def _make_small_cfg(
    activation: str = "screlu",
    use_pairwise_ft: bool = False,
    residual_l2_l3: bool = True,
    use_factorizer: bool = False,
) -> NN3UConfig:
    return NN3UConfig(
        features=FeatureConfig(use_factorizer=use_factorizer),
        arch=ArchitectureConfig(
            ft_dim=64,
            l1_dim=16,
            l2_dim=16,
            l3_dim=16,
            activation=activation,
            use_pairwise_ft=use_pairwise_ft,
            residual_l2_l3=residual_l2_l3,
        ),
    )


def test_fake_quant_weight_bounds_and_ste() -> None:
    torch = pytest.importorskip("torch")
    from model.modules.feature_transformer.quant_aware_ft import fake_quant_weight

    x = torch.tensor([-5.0, -1.234, 0.0, 0.512, 1.98, 4.5], dtype=torch.float32, requires_grad=True)
    y = fake_quant_weight(x, scale=64, clip_val=1.98, qmax=127)

    assert torch.all(y >= -127.0 / 64.0 - 1e-6)
    assert torch.all(y <= 127.0 / 64.0 + 1e-6)
    scaled = y.detach() * 64.0
    assert torch.allclose(scaled, torch.round(scaled), atol=1e-6)

    y.sum().backward()
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))
    assert float(x.grad[1].item()) == pytest.approx(1.0)
    assert float(x.grad[3].item()) == pytest.approx(1.0)
    assert float(x.grad[0].item()) == pytest.approx(0.0)
    assert float(x.grad[-1].item()) == pytest.approx(0.0)


@pytest.mark.parametrize("mode", ["screlu", "crelu"])
def test_fake_quant_activation_grid_and_grad(mode: str) -> None:
    torch = pytest.importorskip("torch")
    from model.modules.feature_transformer.quant_aware_ft import QuantAwareActivation

    act = QuantAwareActivation(mode=mode, qa=255, qat_enabled=True)
    x = torch.tensor([-0.5, 0.0, 0.25, 0.75, 1.0, 1.5], dtype=torch.float32, requires_grad=True)
    y = act(x)

    assert torch.all(y >= 0.0)
    assert torch.all(y <= 1.0)
    assert float(y[0].item()) == 0.0
    assert float(y[1].item()) == 0.0
    assert float(y[4].item()) == 1.0
    assert float(y[5].item()) == 1.0

    y.sum().backward()
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))
    assert float(x.grad[2].item()) > 0.0
    assert float(x.grad[3].item()) > 0.0


def test_quantize_model_dtypes_shapes_and_contiguity() -> None:
    torch = pytest.importorskip("torch")
    from model.nn3u import NN3UNet
    from model.quantize import quantize_model

    torch.manual_seed(7)
    cfg = _make_small_cfg(use_factorizer=True)
    net = NN3UNet(cfg, qat_enabled=True)
    qnet = quantize_model(net)

    assert qnet.ft_weight.dtype == np.int16
    assert qnet.ft_weight.shape == (cfg.features.primary_dim, cfg.arch.ft_dim)
    assert qnet.ft_bias.dtype == np.int16
    assert qnet.ft_bias.shape == (cfg.arch.ft_dim,)

    for arr in (qnet.l1_weight, qnet.l2_weight, qnet.l3_weight, qnet.out_weight):
        assert arr.dtype == np.int8
        assert int(arr.min()) >= -127 and int(arr.max()) <= 127
        assert arr.flags["C_CONTIGUOUS"]

    for arr in (qnet.l1_bias, qnet.l2_bias, qnet.l3_bias, qnet.out_bias):
        assert arr.dtype == np.int32
        assert arr.flags["C_CONTIGUOUS"]

    assert qnet.ft_weight.flags["C_CONTIGUOUS"]
    assert qnet.ft_bias.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("activation", ["screlu", "crelu"])
@pytest.mark.parametrize("use_pairwise_ft", [False, True])
@pytest.mark.parametrize("residual_l2_l3", [True, False])
def test_qat_vs_quantized_eval_parity_all_grids(
    activation: str,
    use_pairwise_ft: bool,
    residual_l2_l3: bool,
) -> None:
    torch = pytest.importorskip("torch")
    from model.nn3u import NN3UNet
    from model.quantize import quantize_model, quantized_eval_cb

    torch.manual_seed(42)
    cfg = _make_small_cfg(
        activation=activation,
        use_pairwise_ft=use_pairwise_ft,
        residual_l2_l3=residual_l2_l3,
        use_factorizer=False,
    )
    net = NN3UNet(cfg, qat_enabled=True).eval()
    with torch.no_grad():
        net.clip_weights_()

    qnet = quantize_model(net)
    rng = np.random.default_rng(1234)
    primary_dim = cfg.features.primary_dim

    for gid in (0, 1, 2):
        stm_bags: List[List[int]] = []
        nstm_bags: List[List[int]] = []
        for _ in range(8):
            k_s = int(rng.integers(6, 24))
            k_n = int(rng.integers(6, 24))
            stm_bags.append(sorted(rng.choice(primary_dim, size=k_s, replace=False).tolist()))
            nstm_bags.append(sorted(rng.choice(primary_dim, size=k_n, replace=False).tolist()))

        stm_flat = [x for bag in stm_bags for x in bag]
        nstm_flat = [x for bag in nstm_bags for x in bag]
        stm_off = np.cumsum([0] + [len(b) for b in stm_bags[:-1]], dtype=np.int32)
        nstm_off = np.cumsum([0] + [len(b) for b in nstm_bags[:-1]], dtype=np.int32)

        fp_preds = net.predict_cb(
            torch.tensor(stm_flat, dtype=torch.int32),
            torch.tensor(stm_off, dtype=torch.int32),
            torch.tensor(nstm_flat, dtype=torch.int32),
            torch.tensor(nstm_off, dtype=torch.int32),
            torch.full((len(stm_bags),), gid, dtype=torch.long),
        ).cpu().numpy()

        q_preds = np.array(
            [quantized_eval_cb(qnet, sb, nb, gid) for sb, nb in zip(stm_bags, nstm_bags)],
            dtype=np.float64,
        )

        max_err = float(np.max(np.abs(fp_preds.astype(np.float64) - q_preds)))
        assert max_err < 12.0, (
            f"QAT vs quantized drift too large for {activation}/pairwise={use_pairwise_ft}/"
            f"res={residual_l2_l3}/gid={gid}: max_err={max_err:.3f} cb"
        )


def test_factorizer_coalescing_matches_virtual_forward() -> None:
    torch = pytest.importorskip("torch")
    from model.modules.features.base import cell_role
    from model.nn3u import NN3UNet
    from model.quantize import quantize_model, quantized_eval_cb

    torch.manual_seed(99)
    cfg = _make_small_cfg(activation="screlu", use_factorizer=True)
    net = NN3UNet(cfg, qat_enabled=True).eval()
    with torch.no_grad():
        net.ft.weight.mul_(0.25)
        net.clip_weights_()

    qnet = quantize_model(net)
    v_off = cfg.features.virtual_offset
    spec = cfg.grids[0]
    mb, lc = 4, 4  # center miniboard, center cell on 3x3
    role_idx = cell_role(mb, spec.n) * 4 + cell_role(lc, spec.n)

    own_primary = cfg.features.cell_offset + spec.cell_offset + mb * spec.num_miniboards + lc
    opp_primary = cfg.features.cell_offset + spec.cell_offset + TOTAL_GRID_CELLS + mb * spec.num_miniboards + lc

    stm_with_virtual = sorted([own_primary, v_off + role_idx])
    nstm_with_virtual = sorted([opp_primary, v_off + 16 + role_idx])

    fp_val = float(
        net.predict_cb(
            torch.tensor(stm_with_virtual, dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor(nstm_with_virtual, dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.long),
        ).item()
    )
    q_val = quantized_eval_cb(qnet, [own_primary], [opp_primary], 0)
    assert abs(fp_val - q_val) < 10.0


def test_serialized_nn3u_matches_in_memory_quantized_eval(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from model.nn3u import NN3UNet
    from model.quantize import quantize_model, quantized_eval_cb
    from model.serialize import load_nn3u, save_nn3u

    torch.manual_seed(2026)
    cfg = _make_small_cfg(use_factorizer=True)
    net = NN3UNet(cfg, qat_enabled=True).eval()

    qnet_mem = quantize_model(net)
    out_path = save_nn3u(net, tmp_path)
    _, qnet_disk = load_nn3u(out_path)

    for gid in (0, 1, 2):
        stm = [0, 7, 42, 100]
        nstm = [1, 8, 43, 101]
        assert quantized_eval_cb(qnet_mem, stm, nstm, gid) == quantized_eval_cb(qnet_disk, stm, nstm, gid)
