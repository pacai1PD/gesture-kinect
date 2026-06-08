#!/usr/bin/env bash
# WSL：landmarks + 训练
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate gesture-kinect

python -m src.landmarks
python -m src.train --extract "$@"
