# Windows：采集 / landmarks / 推理依赖
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$EnvName = "gesture-kinect"

Write-Host "项目目录: $ProjectRoot"
Write-Host "请确保已激活 conda 环境: conda activate $EnvName"
Write-Host "若环境不存在: conda env create -f environment.yml"

pip install torch torchvision
pip install -r requirements.txt

$installKinect = $env:INSTALL_PYK4A -eq "1"
if ($installKinect) {
    pip install pyk4a
} else {
    Write-Host "跳过 pyk4a。Kinect 请先装 Azure Kinect Sensor SDK，再: `$env:INSTALL_PYK4A='1'; .\scripts\install_windows.ps1"
}

python -c "import torch; print('torch', torch.__version__)"
python -c "import mediapipe, cv2, numpy, yaml; print('Windows 依赖 OK')"
