param(
    [string]$InstallerCompiler
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

if (-not $InstallerCompiler) {
    $compilerCommand = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($compilerCommand) {
        $InstallerCompiler = $compilerCommand.Source
    } else {
        $compilerCandidates = @(
            (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
            (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
            (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe")
        )
        $InstallerCompiler = $compilerCandidates |
            Where-Object { Test-Path $_ } |
            Select-Object -First 1
        if (-not $InstallerCompiler) {
            throw "Inno Setup 6 was not found. Install it or pass -InstallerCompiler with the full path to ISCC.exe."
        }
    }
}

$pythonCommand = $null
$pythonPrefix = @()
$pythonLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
if ($pythonLauncher) {
    & $pythonLauncher.Source -3.12 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)" *> $null
    if ($LASTEXITCODE -eq 0) {
        $pythonCommand = $pythonLauncher.Source
        $pythonPrefix = @("-3.12")
    }
}
if (-not $pythonCommand) {
    $pythonPath = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $pythonPath) {
        throw "Python 3.12 or Python on PATH is required to build. Install Python: https://www.python.org/downloads/windows/"
    }
    & $pythonPath.Source -m PyInstaller --version *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller is missing for the selected Python. Run: python -m pip install -r packaging\build-requirements.txt"
    }
    $pythonCommand = $pythonPath.Source
}

$applicationBundle = Join-Path $projectRoot "dist\IMBA"
if (Test-Path $applicationBundle) {
    Remove-Item -LiteralPath $applicationBundle -Recurse -Force
}

& $pythonCommand @pythonPrefix -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --console `
    --name IMBA `
    --distpath (Join-Path $projectRoot "dist") `
    --workpath (Join-Path $projectRoot "build\pyinstaller") `
    --exclude-module torch `
    --exclude-module torchvision `
    --exclude-module torchaudio `
    --exclude-module transformers `
    --exclude-module gradio `
    --exclude-module gradio_client `
    --exclude-module bitsandbytes `
    launcher.py
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE."
}

& $InstallerCompiler (Join-Path $PSScriptRoot "imba.iss")
if ($LASTEXITCODE -ne 0) {
    throw "Inno Setup Compiler failed with exit code $LASTEXITCODE."
}

Write-Host "Installer created: $(Join-Path $projectRoot 'dist\IMBA-Setup.exe')"
