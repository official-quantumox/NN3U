from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from model.config import GridSpec


@dataclass(frozen=True)
class PositionState:
    grid_id: int
    n: int
    side_to_move: int
    target_miniboard: int
    x_boards: Tuple[int, ...]
    o_boards: Tuple[int, ...]
    macro_x: int
    macro_o: int
    macro_draw: int

    @property
    def num_miniboards(self) -> int:
        return self.n * self.n

    def perspective_boards(self, perspective: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, int]:
        if perspective == 0:
            return self.x_boards, self.o_boards, self.macro_x, self.macro_o
        return self.o_boards, self.x_boards, self.macro_o, self.macro_x


@dataclass(frozen=True)
class SparseDelta:
    added: Tuple[int, ...]
    removed: Tuple[int, ...]


def build_line_masks(n: int) -> Tuple[int, ...]:
    masks: List[int] = []
    for r in range(n):
        m = 0
        for c in range(n):
            m |= 1 << (r * n + c)
        masks.append(m)
    for c in range(n):
        m = 0
        for r in range(n):
            m |= 1 << (r * n + c)
        masks.append(m)
    d1 = 0
    d2 = 0
    for i in range(n):
        d1 |= 1 << (i * n + i)
        d2 |= 1 << (i * n + (n - 1 - i))
    masks.append(d1)
    masks.append(d2)
    return tuple(masks)


LINE_MASKS_BY_N = {
    3: build_line_masks(3),
    4: build_line_masks(4),
    5: build_line_masks(5),
}


def cell_role(idx: int, n: int) -> int:
    r, c = divmod(idx, n)
    if (n % 2 == 1) and r == (n // 2) and c == (n // 2):
        return 0
    if (r == 0 or r == n - 1) and (c == 0 or c == n - 1):
        return 1
    if r == 0 or r == n - 1 or c == 0 or c == n - 1:
        return 2
    return 3


class FeatureSlice(ABC):
    def __init__(self, name: str, offset: int, dim: int) -> None:
        self.name = name
        self.offset = offset
        self.dim = dim

    @abstractmethod
    def extract(self, state: PositionState, spec: GridSpec, perspective: int) -> List[int]:
        raise NotImplementedError

    def extract_virtual(self, state: PositionState, spec: GridSpec, perspective: int) -> List[int]:
        return []

    def compute_delta(
        self,
        prev_indices: Sequence[int],
        next_indices: Sequence[int],
    ) -> SparseDelta:
        prev_set = set(prev_indices)
        next_set = set(next_indices)
        added = tuple(sorted(next_set - prev_set))
        removed = tuple(sorted(prev_set - next_set))
        return SparseDelta(added=added, removed=removed)
