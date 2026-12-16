# NN3U

This is the trainer repository of the NN3U neural network. If you are interested in training this neural network, here is a quick guide:

## Quick start

If you have Bash and Python 3 (with PyTorch installed), just run:

```bash
bash scripts/train.sh
```

Any extra flags you pass get forwarded straight to `train.py`:

```bash
bash scripts/train.sh --epochs 20 --out-dir runs/test
```

## Training workflow

Do a short smoke test before actual training:

```bash
bash scripts/train.sh --epochs 2 --steps-per-epoch 200 --log-interval 50 --out-dir runs/smoke
```

Once that looks right and drops a `.nn3u` file in `runs/smoke/`, move to a full run. If you have enough RAM to hold the dataset, pass `--preload` to load everything into a compact CSR store, it's much faster than streaming from disk. On PyTorch 2.x, `--compile` is recommended turning on.

```bash
PYTHONPATH=. python3 train.py \
  --data "data/*.bin" \
  --val-data "data/val/*.bin" \
  --preload \
  --compile \
  --batch-size 16384 \
  --optimizer ranger \
  --lr 1e-3 \
  --epochs 100 \
  --steps-per-epoch 5000 \
  --amp bf16 \
  --save-every 5 \
  --export-every 10 \
  --out-dir runs/nn3u_full
```

If a run gets interrupted, pick it back up from any saved `.pt` checkpoint:

```bash
PYTHONPATH=. python3 train.py --data "data/*.bin" --resume runs/nn3u_full/last.pt --out-dir runs/nn3u_full
```

## Running `train.py` directly

If you already have `.bin` (QOXD) or `.utttn` files locally, skip `train.sh` and run `train.py` from the repo root with `PYTHONPATH=.`.

A few common adjustments depending on your setup:
On older GPUs without `bf16`, switch to `--amp fp16`. For CPU or Apple Silicon, set `--device cpu` (or `mps`), `--amp none`, and drop `--batch-size` down to approximately `4096`. If you're tight on RAM, leave off `--preload` so it streams instead, and tune `--shuffle-buffer` (default `65536`) or `--chunk-size` as needed.

You can also fine-tune a single grid size without touching the others using `--freeze-heads` (`0` = 3x3, `1` = 4x4, `2` = 5x5):

```bash
PYTHONPATH=. python3 train.py --data "data/*.bin" --resume runs/nn3u_full/best.pt --freeze-heads 0,1 --lr 1e-4
```

## Common options

The flags you'll likely be interested to add are listed here. Run `python3 train.py --help` for everything else.

| Flag | Default | What it does |
| --- | --- | --- |
| `--data` / `--val-data` | *(req)* / `None` | Training and validation paths or globs (`.bin` or `.utttn`). |
| `--preload` | `False` | Load the full dataset into RAM before training. |
| `--batch-size` | `16384` | Positions per batch. |
| `--num-workers` | `4` | C++ dataloader threads (`--no-native` falls back to Python). |
| `--ft-dim` | `512` | Feature transformer width per perspective (multiple of 32). |
| `--l1-dim`, `--l2-dim`, `--l3-dim` | `32` | Hidden layer sizes per grid head. |
| `--activation` | `screlu` | `screlu` or `crelu`. |
| `--no-qat` | `False` | Turn off quantization-aware fake-quantization. |
| `--wdl-lambda` | `0.5` | Blend weight on WDL outcome (`1 - lambda` on eval). |
| `--eval-power` | `2.0` | Loss exponent (e.g. `2.0` MSE, `2.6` power). Use `--use-huber` for Huber loss. |
| `--optimizer` | `ranger` | `ranger` or `adamw`. |
| `--lr` / `--min-lr` | `1e-3` / `1e-5` | Peak and floor learning rates (`--scheduler`: `cosine`, `linear`, `constant`). |
| `--amp` | `bf16` | Mixed precision: `bf16`, `fp16`, or `none`. |
| `--device` | `cuda` | `cuda`, `cuda:0`, `cpu`, or `mps`. |
| `--out-dir` | `runs/nn3u` | Where checkpoints (`.pt`), `metrics.jsonl`, and `.nn3u` exports go. |
| `--save-every` / `--export-every` | `5` / `0` | Checkpoint and `.nn3u` export frequency in epochs (`0` = end only). |

## License

This project is licensed under [**GNU General Public License version 3**](https://github.com/official-quantumox/NN3U/blob/main/LICENSE) (GPLv3).
