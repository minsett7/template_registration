param(
    [string]$PythonCommand = "python"
)

$ErrorActionPreference = "Stop"

$InferenceRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $InferenceRoot
$VenvRoot = Join-Path $InferenceRoot ".venv"
$VenvPython = Join-Path $VenvRoot "Scripts\python.exe"
$Requirements = Join-Path $InferenceRoot "requirements-cpu.txt"
$ReleaseName = "pp_doclayout_v3_epoch29_deployment_v1"
$ReleaseZip = Join-Path $ProjectRoot "$ReleaseName.zip"
$ModelsRoot = Join-Path $InferenceRoot "models"
$ModelRoot = Join-Path $ModelsRoot $ReleaseName
$ExpectedReleaseHash = "EF54B84B38D0A45D51F2D8B14624B63D2A5B73D15ACFE99F3FF70A5E2092299B"

if (-not (Test-Path -LiteralPath (Join-Path $ModelRoot "inference.pdiparams"))) {
    if (-not (Test-Path -LiteralPath $ReleaseZip)) {
        throw "Model is missing. Put $ReleaseName.zip in $ProjectRoot and rerun setup."
    }

    $ActualReleaseHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ReleaseZip).Hash
    if ($ActualReleaseHash -ne $ExpectedReleaseHash) {
        throw "Model ZIP checksum mismatch. Expected $ExpectedReleaseHash but found $ActualReleaseHash."
    }

    Write-Host "Extracting verified epoch-29 model release"
    New-Item -ItemType Directory -Force -Path $ModelsRoot | Out-Null
    Expand-Archive -LiteralPath $ReleaseZip -DestinationPath $ModelsRoot -Force
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating CPU inference environment at $VenvRoot"
    & $PythonCommand -m venv $VenvRoot
}

Write-Host "Updating packaging tools"
& $VenvPython -m pip install --upgrade pip setuptools wheel

Write-Host "Installing PaddlePaddle 3.3.0 CPU"
& $VenvPython -m pip install `
    "paddlepaddle==3.3.0" `
    --index-url "https://www.paddlepaddle.org.cn/packages/stable/cpu/"

Write-Host "Installing PP-DocLayoutV3 inference dependencies"
& $VenvPython -m pip install -r $Requirements

Write-Host "Verifying the CPU environment and imported model"
& $VenvPython (Join-Path $InferenceRoot "verify_environment.py")

Write-Host ""
Write-Host "CPU inference environment is ready."
Write-Host "Python: $VenvPython"
