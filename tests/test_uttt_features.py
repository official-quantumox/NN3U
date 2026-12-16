from __future__ import annotations

from model.config import NN3UConfig
from model.modules.features.base import PositionState
from model.modules.features.feature_set import UTTTFeatureSet


def test_config_dimensions_and_hashes() -> None:
    cfg = NN3UConfig()
    cfg.validate()
    assert cfg.features.primary_dim == 2656
    assert cfg.features.total_dim == 2688
    assert cfg.features.total_dim % 64 == 0
    assert cfg.arch.ft_dim == 512
    assert cfg.arch.num_heads == 3
    assert len(cfg.architecture_hash()) == 16
    assert NN3UConfig.from_dict(cfg.to_dict()) == cfg


def test_feature_bounds_and_ply_deltas_all_grids() -> None:
    cfg = NN3UConfig()
    fset = UTTTFeatureSet(cfg)

    for gid, n in ((0, 3), (1, 4), (2, 5)):
        n2 = n * n
        xb = [0] * n2
        ob = [0] * n2
        xb[0] = (1 << 0) | (1 << 1)
        ob[1] = (1 << 0) | (1 << n)
        st1 = PositionState(
            grid_id=gid,
            n=n,
            side_to_move=0,
            target_miniboard=0,
            x_boards=tuple(xb),
            o_boards=tuple(ob),
            macro_x=1 << 2,
            macro_o=0,
            macro_draw=0,
        )
        dual = fset.extract_dual(st1)
        assert dual.grid_id == gid
        assert all(0 <= i < cfg.features.total_dim for i in dual.stm_indices)
        assert all(0 <= i < cfg.features.total_dim for i in dual.nstm_indices)
        assert len(dual.stm_indices) == len(set(dual.stm_indices))
        assert len(dual.nstm_indices) == len(set(dual.nstm_indices))

        xb2 = list(xb)
        xb2[0] |= 1 << 2
        st2 = PositionState(
            grid_id=gid,
            n=n,
            side_to_move=1,
            target_miniboard=2,
            x_boards=tuple(xb2),
            o_boards=tuple(ob),
            macro_x=(1 << 2) | (1 << 0),
            macro_o=0,
            macro_draw=0,
        )
        d0, d1 = fset.compute_ply_deltas(st1, st2)
        p0_prev = set(fset.extract_perspective(st1, 0))
        p0_next = set(fset.extract_perspective(st2, 0))
        p1_prev = set(fset.extract_perspective(st1, 1))
        p1_next = set(fset.extract_perspective(st2, 1))
        assert (p0_prev - set(d0.removed)) | set(d0.added) == p0_next
        assert (p1_prev - set(d1.removed)) | set(d1.added) == p1_next
