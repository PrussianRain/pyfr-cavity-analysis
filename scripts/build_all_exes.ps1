# Build the one-file executables with PyInstaller.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\build_all_exes.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$tmp = Join-Path $root "_build_tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TMP = $tmp
$env:TEMP = $tmp

$targets = @(
  @{ Dir = "Alpha";  Spec = "PyFRAlpha.spec";  Exe = "PyFRAlpha.exe" },
  @{ Dir = "Doak3M"; Spec = "PyFRDoak3M.spec"; Exe = "PyFRDoak3M.exe" },
  @{ Dir = "Howe";   Spec = "PyFRHowe.spec";   Exe = "PyFRHowe.exe" },
  @{ Dir = "MPT";    Spec = "PyFRMPT.spec";    Exe = "PyFRMPT.exe" },
  @{ Dir = "MPT";    Spec = "PyFRMPT3D.spec";  Exe = "PyFRMPT3D.exe" },
  @{ Dir = "Model";  Spec = "PyFRModel.spec";  Exe = "PyFRModel.exe" },
  @{ Dir = "Model";  Spec = "PyFRQSweep.spec"; Exe = "PyFRQSweep.exe" },
  @{ Dir = "probe";  Spec = "ProbeGUI.spec";   Exe = "ProbeGUI.exe" },
  @{ Dir = "slice";  Spec = "PyFRSlice.spec";  Exe = "PyFRSlice.exe" },
  @{ Dir = "Suite";  Spec = "PyFRSuite.spec";  Exe = "PyFRSuite.exe" },
  @{ Dir = "wall";   Spec = "PyFRWall.spec";   Exe = "PyFRWall.exe" }
)

$failed = @()
foreach ($t in $targets) {
  $dir = Join-Path $root $t.Dir
  Write-Host "`n=== $($t.Dir) / $($t.Spec) ==="
  Push-Location $dir
  try {
    python -m PyInstaller --noconfirm --clean $t.Spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller exit $LASTEXITCODE" }
    $exe = Join-Path $dir "dist\$($t.Exe)"
    if (Test-Path -LiteralPath $exe) {
      Copy-Item -LiteralPath $exe -Destination (Join-Path $dir $t.Exe) -Force
      Write-Host "OK: $($t.Exe)"
    } else {
      throw "missing dist\$($t.Exe)"
    }
  } catch {
    Write-Host "FAIL: $($t.Dir)/$($t.Spec) -- $_"
    $failed += "$($t.Dir)/$($t.Spec)"
  } finally {
    Pop-Location
  }
}

Write-Host "`n=== summary ==="
if ($failed.Count -eq 0) {
  Write-Host "All builds succeeded."
} else {
  Write-Host ("Failed: " + ($failed -join ", "))
  exit 1
}
