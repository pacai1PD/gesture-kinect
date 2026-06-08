#!/usr/bin/env bash
# WSL：仅训练依赖（CUDA PyTorch + requirements）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

source ~/miniconda3/etc/profile.d/conda.sh
ENV_NAME="gesture-kinect"

if ! conda env list | grep -q "^${ENV_NAME} "; then
  echo "创建 conda 环境: ${ENV_NAME}"
  conda env create -f environment.yml
else
  echo "环境 ${ENV_NAME} 已存在"
fi

conda activate "${ENV_NAME}"

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import mediapipe, cv2, numpy, yaml; print('训练依赖 OK')"
echo "完成: conda activate ${ENV_NAME}"
