from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, Optional


class TrainingLogger:
    def __init__(self, jsonl_path: Optional[Path] = None) -> None:
        self.jsonl_path = jsonl_path
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.start_time = time.perf_counter()
        self.is_tty = sys.stdout.isatty()
        self._last_inline_len = 0

    def _clear_inline(self) -> None:
        if self.is_tty and self._last_inline_len > 0:
            sys.stdout.write("\r" + (" " * self._last_inline_len) + "\r")
            sys.stdout.flush()
            self._last_inline_len = 0

    def log_progress(
        self,
        epoch: int,
        total_epochs: int,
        epoch_step: int,
        steps_per_epoch: int,
        lr: float,
        pos_per_sec: float,
        metrics: Dict[str, float],
        eta_s: float,
    ) -> None:
        if not self.is_tty:
            return
        pct = 100.0 * float(epoch_step) / max(1, steps_per_epoch)
        line = (
            f"[ep {epoch}/{total_epochs}] {epoch_step}/{steps_per_epoch} ({pct:5.1f}%) "
            f"loss={metrics.get('loss', 0.0):.5f} mae={metrics.get('mae_prob', 0.0):.5f} "
            f"lr={lr:.2e} {pos_per_sec:,.0f} pos/s eta={eta_s:.0f}s"
        )
        pad = max(0, self._last_inline_len - len(line))
        sys.stdout.write("\r" + line + (" " * pad))
        sys.stdout.flush()
        self._last_inline_len = len(line)

    def log_step(
        self,
        epoch: int,
        total_epochs: int,
        step: int,
        total_steps: int,
        lr: float,
        pos_per_sec: float,
        metrics: Dict[str, float],
        phase: str = "train",
        eta_s: Optional[float] = None,
    ) -> None:
        self._clear_inline()
        elapsed = time.perf_counter() - self.start_time
        parts = [
            f"[{phase}]",
            f"ep={epoch}/{total_epochs}",
            f"step={step}/{total_steps}",
            f"loss={metrics.get('loss', 0.0):.5f}",
            f"mae={metrics.get('mae_prob', 0.0):.5f}",
        ]
        for g in ("3x3", "4x4", "5x5"):
            key = f"loss_{g}"
            if key in metrics:
                parts.append(f"{g}={metrics[key]:.5f}")
        parts.append(f"lr={lr:.2e}")
        parts.append(f"pos/s={pos_per_sec:,.0f}")
        if eta_s is not None:
            parts.append(f"eta={eta_s:.0f}s")
        parts.append(f"t={elapsed:.1f}s")
        print(" ".join(parts), flush=True)

        if self.jsonl_path is not None:
            rec = {
                "phase": phase,
                "epoch": epoch,
                "step": step,
                "lr": lr,
                "pos_per_sec": pos_per_sec,
                "elapsed_s": elapsed,
                **metrics,
            }
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
