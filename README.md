# 手势数字识别（0–9）

Azure Kinect DK（或摄像头）+ MediaPipe 手部关键点 + 轻量 MLP/CNN 分类器。

| 环境 | 用途 |
|------|------|
| **Windows** | 采集 `capture`、提取 `landmarks`、实时推理 `infer`（Kinect 需本机 [Sensor SDK](https://github.com/microsoft/Azure-Kinect-Sensor-SDK) + `pyk4a`） |
| **WSL2** | 仅训练 `train`（需 NVIDIA GPU）；训练前可在 WSL 或 Windows 跑 `landmarks` |

## 项目结构

```
gesture-kinect/
├── configs/
│   └── default.yaml          # 配置文件
├── src/
│   ├── __init__.py
│   ├── capture.py            # 数据采集（Kinect/Webcam/Video）
│   ├── landmarks.py          # MediaPipe 关键点提取
│   ├── model.py              # MLP / CNN1d 模型定义
│   ├── dataset.py            # PyTorch Dataset/DataLoader
│   ├── train.py              # 训练脚本
│   ├── infer.py              # 实时推理
│   └── utils.py              # 工具函数
├── scripts/
│   ├── install_windows.ps1   # Windows 环境安装
│   ├── install_wsl.sh        # WSL 环境安装
│   ├── capture.ps1           # 快捷采集脚本（PowerShell）
│   ├── capture.bat           # 快捷采集脚本（CMD）
│   ├── infer.ps1             # 快捷推理脚本（PowerShell）
│   ├── infer.bat             # 快捷推理脚本（CMD）
│   └── train.sh              # WSL 训练脚本
├── data/
│   ├── raw/                  # 原始采集图像（按类别子目录 0-9）
│   └── landmarks/            # 提取的关键点 .npy 文件
├── models/
│   ├── best.pt               # 最佳模型权重
│   └── last.pt               # 最新模型权重
├── logs/                     # 训练日志（JSON 格式）
├── requirements.txt          # Python 依赖
└── README.md
```

## 1. Windows：环境（采集与推理）

Conda 环境名建议仍为 `gesture-kinect`（与 WSL 一致，便于复制整个项目）。

```powershell
cd C:\path\to\gesture-kinect
.\scripts\install_windows.ps1
conda activate gesture-kinect
```

Kinect：先安装 [Azure Kinect Sensor SDK](https://github.com/microsoft/Azure-Kinect-Sensor-SDK)，再 `pip install pyk4a`。未安装时自动回退摄像头。

### 采集

```powershell
python -m src.capture                  # 优先 Kinect，否则摄像头
python -m src.capture --source kinect  # 仅使用 Kinect
python -m src.capture --source 0       # 指定摄像头索引
.\scripts\capture.ps1                  # PowerShell 快捷脚本
.\scripts\capture.bat                  # CMD 快捷脚本
```

按键 **0-9** 保存到 `data/raw/{label}/`，**q** / **ESC** 退出。每类建议 50-100 张。

### 提取关键点（Windows 或 WSL 均可）

```powershell
python -m src.landmarks
```

该脚本会从 `data/raw/` 读取图像，使用 MediaPipe 提取 21 个手部关键点（63 维向量，x/y/z 坐标），保存到 `data/landmarks/`。

### 实时推理

```powershell
python -m src.infer
python -m src.infer --checkpoint models/best.pt --source kinect
python -m src.infer --threshold 0.7  # 调整置信度阈值
.\scripts\infer.ps1                  # PowerShell 快捷脚本
.\scripts\infer.bat                  # CMD 快捷脚本
```

推理时会显示手部关键点标注、预测数字及置信度。

## 2. WSL：训练

将 Windows 上采集的 `data/raw/`（及可选 `data/landmarks/`）复制到 WSL 同路径，或直接在 WSL 跑 `landmarks` + `train`。

```bash
cd ~/project/gesture-kinect
bash scripts/install_wsl.sh
conda activate gesture-kinect

python -m src.landmarks              # 若尚未在 Windows 提取
python -m src.train --extract        # 提取 landmarks + 训练
# 或
bash scripts/train.sh
```

训练参数可通过命令行或 `configs/default.yaml` 调整：
- `--model`: 选择模型类型 `mlp`（默认）或 `cnn1d`
- `--epochs`: 训练轮数
- `--batch-size`: 批次大小
- `--lr`: 学习率

训练过程中会保存最佳模型到 `models/best.pt`，最新模型到 `models/last.pt`，训练日志到 `logs/train_YYYYMMDD_HHMMSS.json`。

验证 GPU：`python -c "import torch; print(torch.cuda.is_available())"`

## 3. 复制到 Windows 做推理

WSL 训练完成后，将整个项目目录复制到 Windows（例如 `\\wsl$\...\gesture-kinect` → `C:\gesture-kinect`），在 Windows 激活同一 conda 环境后运行 `infer`。

**最少文件子集**（仅推理、已有 `best.pt` 时）：
- `models/best.pt`
- `configs/default.yaml`
- `src/`（`infer.py`, `capture.py`, `landmarks.py`, `model.py`, `utils.py`, `__init__.py`）
- `requirements.txt`（环境已装可跳过）

完整复制更简单，且便于继续在 Windows 上采集与再训练 landmarks。

## 配置

编辑 `configs/default.yaml` 调整：
- MediaPipe 检测/跟踪置信度
- 模型类型（MLP/CNN1d）与超参数
- 训练参数（批次大小、学习率、早停等）
- 推理置信度阈值

## 模型说明

### MLP（默认）
- 输入：63 维手部关键点向量
- 隐藏层：128 → 64（可配置）
- 输出：10 类数字
- Dropout：0.3（可配置）

### CNN1d
- 输入：3 通道 × 21 长度（将 63 维重塑）
- 卷积层：3 → 32 → 64（3×3 卷积 + ReLU）
- 全局平均池化 + 全连接层
- 输出：10 类数字

## 常见问题

- **Kinect 打不开**：确认 SDK 与 `pyk4a` 在 Windows 本机安装；用 Kinect Viewer 先测硬件；关闭其他占用 Kinect 的程序。
- **无摄像头画面**：`python -m src.capture --source 0` 或 `--source path\to\video.mp4`；检查摄像头驱动。
- **训练无数据**：先有 `data/landmarks/{0-9}/*.npy`；运行 `python -m src.landmarks` 或 `python -m src.train --extract`。
- **模型加载失败**：确保 `models/best.pt` 存在且与当前代码版本兼容。
