from __future__ import annotations

from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import List, Tuple


@dataclass(frozen=True)
class DataloaderConfig:
    data_paths: Tuple[str, ...]
    batch_size: int = 16384
    num_workers: int = 4
    queue_depth: int = 8
    shuffle_buffer: int = 65536
    seed: int = 20261210
    cyclic: bool = True
    include_virtual: bool = True
    pin_memory: bool = True
    device: str = "cuda"
    preload: bool = False
    chunk_size: int = 0
    drop_last: bool = False

    def resolve_files(self) -> List[str]:
        resolved: List[str] = []
        for pattern in self.data_paths:
            matches = sorted(glob(pattern, recursive=True))
            if matches:
                for m in matches:
                    if Path(m).is_file():
                        resolved.append(str(Path(m).resolve()))
            elif Path(pattern).is_file():
                resolved.append(str(Path(pattern).resolve()))
        return resolved
