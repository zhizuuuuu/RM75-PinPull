[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [string]$CondaExecutable
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($env:OS -ne 'Windows_NT') {
    throw 'Run this script in Windows PowerShell, not inside WSL.'
}

$ProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$Requirements = (Resolve-Path -LiteralPath (Join-Path $ProjectRoot 'requirements-client.txt')).ProviderPath
$EnvironmentName = 'pi05_client'

function Find-CondaApplication {
    param([string]$ExplicitPath)
    if ($ExplicitPath) {
        $resolved = (Resolve-Path -LiteralPath $ExplicitPath).ProviderPath
        if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
            throw "Conda executable is not a file: $resolved"
        }
        if ([IO.Path]::GetExtension($resolved) -notin @('.exe', '.bat')) {
            throw 'CondaExecutable must point to conda.exe or conda.bat.'
        }
        return $resolved
    }
    if ($env:CONDA_EXE -and (Test-Path -LiteralPath $env:CONDA_EXE -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $env:CONDA_EXE).ProviderPath
    }
    foreach ($name in @('conda.exe', 'conda.bat')) {
        $command = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command) { return $command.Source }
    }
    throw 'Windows conda was not found. Open Anaconda PowerShell Prompt or pass -CondaExecutable C:\path\Scripts\conda.exe.'
}

function Invoke-CondaChecked {
    param([string[]]$Arguments)
    & $script:CondaPath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Conda command failed (exit $LASTEXITCODE): $($Arguments -join ' ')"
    }
}

$CondaPath = Find-CondaApplication $CondaExecutable
# conda run on Windows uses a batch wrapper. Its working directory must be a
# local Windows directory; all project file arguments remain absolute UNC paths.
$NativeWorkingDirectory = [IO.Path]::GetTempPath()
Push-Location -LiteralPath $NativeWorkingDirectory
try {
    Write-Host "Conda: $CondaPath"
    Write-Host "Project: $ProjectRoot"
    Invoke-CondaChecked -Arguments @('--version')
    $environmentJson = & $CondaPath env list --json
    if ($LASTEXITCODE -ne 0) { throw "Cannot list conda environments (exit $LASTEXITCODE)." }
    $environmentList = ($environmentJson -join "`n") | ConvertFrom-Json
    $existing = @($environmentList.envs | Where-Object { (Split-Path -Leaf $_) -eq $EnvironmentName })

    if ($CheckOnly) {
        if ($existing.Count -eq 0) {
            throw 'pi05_client does not exist. Run setup_windows.ps1 without -CheckOnly to create it.'
        }
        $CheckScript = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'check_environment.py')).ProviderPath
        Invoke-CondaChecked -Arguments @('run', '-n', $EnvironmentName, '--no-capture-output', 'python', $CheckScript, '--requirements', $Requirements)
        Write-Host 'Dependency metadata checks passed. No robot, camera, tunnel, or model was opened.'
        return
    }

    if ($existing.Count -gt 0) {
        Write-Host "Environment already exists: $($existing -join ', ')"
        Write-Host 'No packages were installed or upgraded. Check it with:'
        Write-Host "& '$PSCommandPath' -CheckOnly -CondaExecutable '$CondaPath'"
        return
    }

    Invoke-CondaChecked -Arguments @('create', '-n', $EnvironmentName, 'python=3.11', 'pip', '-y')
    Invoke-CondaChecked -Arguments @('run', '-n', $EnvironmentName, '--no-capture-output', 'python', '-m', 'pip', 'install', '-r', $Requirements)
    Invoke-CondaChecked -Arguments @('run', '-n', $EnvironmentName, '--no-capture-output', 'python', '-m', 'pip', 'check')
    Write-Host 'pi05_client was created. Run this script with -CheckOnly to inspect its package versions.'
    Write-Host 'Activate with: conda activate pi05_client'
    Write-Host 'Then use Windows Python from the project UNC path. This script does not start hardware.'
} finally {
    Pop-Location
}
