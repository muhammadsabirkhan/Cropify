Param(
    [switch]$ForceInstall,
    [string]$Python = "python"
)

# Ensure script runs from repository root
$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $root

$venvPath = Join-Path $root ".venv"

if (-not (Test-Path $venvPath)) {
    Write-Output "Creating virtual environment at $venvPath"
    & $Python -m venv $venvPath
} else {
    Write-Output "Virtual environment exists at $venvPath"
}

$pythonExe = Join-Path $venvPath "Scripts\python.exe"
$requirementsFile = Join-Path $root "requirements.txt"
$installStamp = Join-Path $venvPath "requirements.sha256"

if (-not (Test-Path $pythonExe)) {
    Write-Error "Python executable not found in virtualenv: $pythonExe. Ensure Python is available as '$Python' on PATH and retry."
    exit 1
}

if (-not (Test-Path $requirementsFile)) {
    Write-Error "Requirements file not found: $requirementsFile"
    exit 1
}

$currentHash = (Get-FileHash -Algorithm SHA256 $requirementsFile).Hash
$previousHash = if (Test-Path $installStamp) { Get-Content $installStamp -Raw } else { "" }

if ($ForceInstall -or $currentHash -ne $previousHash) {
    if ($ForceInstall) {
        Write-Output "Force install requested; refreshing dependencies..."
    } else {
        Write-Output "Dependencies changed; installing requirements..."
    }

    Write-Output "Upgrading pip and installing requirements..."
    & $pythonExe -m pip install --upgrade pip
    & $pythonExe -m pip install -r $requirementsFile
    Set-Content -Path $installStamp -Value $currentHash -NoNewline
} else {
    Write-Output "Dependencies already up to date; skipping install."
}

Write-Output "Starting Streamlit app..."
& $pythonExe -m streamlit run "app/main.py"
