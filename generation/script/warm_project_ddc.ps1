$ErrorActionPreference = "Stop"

$workspaceRoot = Split-Path -Parent $PSScriptRoot
$projectPath = Join-Path $workspaceRoot "StereoDataset\\StereoDataset.uproject"
$logDir = Join-Path $workspaceRoot "script\\logs"
$projectCachePath = "D:\\UnrealCache\\StereoDataset\\ProjectDerivedData"

if (-not (Test-Path $projectPath)) {
    throw "Unreal project not found: $projectPath"
}

if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}

if (-not (Test-Path $projectCachePath)) {
    New-Item -ItemType Directory -Path $projectCachePath -Force | Out-Null
}

$editorCmd = $env:UE_EDITOR_CMD
if (-not $editorCmd -or -not (Test-Path $editorCmd)) {
    $candidates = @(
        "D:\\UE_5.5\\Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe",
        "C:\\Program Files\\Epic Games\\UE_5.5\\Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe",
        "D:\\Program Files\\Epic Games\\UE_5.5\\Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe",
        "E:\\Program Files\\Epic Games\\UE_5.5\\Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe",
        "C:\\Epic Games\\UE_5.5\\Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe",
        "D:\\Epic Games\\UE_5.5\\Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe",
        "E:\\Epic Games\\UE_5.5\\Engine\\Binaries\\Win64\\UnrealEditor-Cmd.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            $editorCmd = $candidate
            break
        }
    }
}

if (-not $editorCmd -or -not (Test-Path $editorCmd)) {
    throw "Could not find UnrealEditor-Cmd.exe for UE 5.5. Set UE_EDITOR_CMD first."
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logPath = Join-Path $logDir ("warm_project_ddc_{0}.log" -f $timestamp)

Write-Host "[INFO] UnrealEditor-Cmd: $editorCmd"
Write-Host "[INFO] Project: $projectPath"
Write-Host "[INFO] Project DDC path: $projectCachePath"
Write-Host "[INFO] Log: $logPath"

& $editorCmd `
    $projectPath `
    -run=DerivedDataCache `
    -fill `
    -projectonly `
    -unattended `
    -nop4 `
    -nosplash `
    -stdout `
    -FullStdOutLogOutput `
    "-log=$logPath"

$exitCode = $LASTEXITCODE
Write-Host "[INFO] Unreal exit code: $exitCode"
exit $exitCode
