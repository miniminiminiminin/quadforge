<#
.SYNOPSIS
  Stages a self-contained single-EXE portable QuadForge distribution folder (`dist/`)
  containing ONLY quadforge.exe + LICENSE + README.md.
  Zero cuBLAS/cuBLASLt DLLs, zero CUDA Toolkit DLLs, zero OpenCV, zero Python,
  zero Blender, zero tessera.exe, zero external specs/ folder!
#>
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Dist = Join-Path $RepoRoot "dist"
if (Test-Path $Dist) { Remove-Item -Recurse -Force $Dist }
New-Item -ItemType Directory -Force -Path $Dist | Out-Null

$Exe = Join-Path $RepoRoot "target\release\quadforge.exe"
if (-not (Test-Path $Exe)) {
    throw "Release binary not found at $Exe. Run `cargo build --release` first."
}
Copy-Item $Exe (Join-Path $Dist "quadforge.exe") -Force
Copy-Item (Join-Path $RepoRoot "LICENSE") (Join-Path $Dist "LICENSE") -Force
Copy-Item (Join-Path $RepoRoot "README.md") (Join-Path $Dist "README.md") -Force

Write-Host "[QuadForge] Staged single-EXE standalone distribution -> $Dist"
Get-ChildItem $Dist | Select-Object Name, @{N='MB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize
