# Windows 采集：Kinect 优先，失败回退摄像头
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$argList = @()
if ($args.Count -gt 0) {
    $s = $args[0]
    if ($s -eq "kinect") { $argList = @("--source", "kinect") }
    elseif ($s -match '^\d+$') { $argList = @("--source", $s) }
    else { $argList = @("--source", $s) }
}
python -m src.capture @argList
