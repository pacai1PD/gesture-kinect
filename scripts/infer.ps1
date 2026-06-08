# Windows 实时推理
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$ckpt = "models/best.pt"
$extra = @()
if ($args.Count -ge 1) { $ckpt = $args[0] }
if ($args.Count -ge 2) { $extra = @("--source", $args[1]) }
python -m src.infer --checkpoint $ckpt @extra
