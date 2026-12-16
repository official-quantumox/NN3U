#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$ROOT_DIR/data"

# Check for python3, fallback to python, or exit with an error
if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "Error: Python is not installed. Please install Python 3 and try again." >&2
    exit 1
fi

mkdir -p "$DATA_DIR"

# Fetch file list from GitHub API
echo "Checking for Gen1 .bin datasets..."
"$PYTHON_BIN" - "$DATA_DIR" <<'EOF'
import json
import os
import sys
import urllib.parse
import urllib.request

data_dir = sys.argv[1]
owner = "official-quantumox"
repo = "datasets"
branch = "main"
folder = "Gen1"

api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{folder}?ref={branch}"
req = urllib.request.Request(api_url, headers={"User-Agent": "train-script"})

with urllib.request.urlopen(req) as resp:
    items = json.loads(resp.read().decode("utf-8"))

bin_files = [
    item for item in items
    if item.get("type") == "file" and item.get("name", "").endswith(".bin")
]

if not bin_files:
    print("Error: No .bin files found in repository.", file=sys.stderr)
    sys.exit(1)

def is_lfs_pointer(path):
    if not os.path.exists(path) or os.path.getsize(path) > 1024:
        return False
    with open(path, "rb") as f:
        return f.read(42).startswith(b"version https://git-lfs.github.com/spec/v1")

for item in bin_files:
    name = item["name"]
    dest = os.path.join(data_dir, name)

    if os.path.exists(dest) and not is_lfs_pointer(dest):
        print(f"Already exists, skipping: {name}")
        continue

    encoded_path = urllib.parse.quote(f"{folder}/{name}")
    lfs_url = f"https://media.githubusercontent.com/media/{owner}/{repo}/{branch}/{encoded_path}"

    print(f"Downloading {name}...")
    urllib.request.urlretrieve(lfs_url, dest)

print("Dataset download complete.")
EOF

# Run training
PYTHONPATH="$ROOT_DIR" "$PYTHON_BIN" "$ROOT_DIR/train.py" \
    --data "$DATA_DIR/*.bin" \
    --batch-size 16384 \
    --num-workers 4 \
    --optimizer ranger \
    --lr 1e-3 \
    --epochs 100 \
    --steps-per-epoch 5000 \
    --amp bf16 \
    --out-dir "$ROOT_DIR/runs/nn3u_default" \
    "$@"
