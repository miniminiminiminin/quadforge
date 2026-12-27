<#
.SYNOPSIS
  Build and install the QuadForge Rust engine into %USERPROFILE%\.local\bin (or Cargo bin).
#>
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
Push-Location $RepoRoot
try {
    Write-Host "[QuadForge] Building optimized release binary..."
    cargo build --release
    $Bin = Join-Path $RepoRoot "target\release\quadforge.exe"
    $DestDir = Join-Path $env:USERPROFILE ".local\bin"
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    Copy-Item $Bin (Join-Path $DestDir "quadforge.exe") -Force
    Write-Host "[QuadForge] Installed -> $(Join-Path $DestDir 'quadforge.exe')"
    & (Join-Path $DestDir "quadforge.exe") doctor
} finally {
    Pop-Location
}
