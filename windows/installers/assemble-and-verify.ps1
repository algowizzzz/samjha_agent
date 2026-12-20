# Rejoins the split JDK 25 and JDK 21 files and checks every installer against SHA256SUMS.
# Run in PowerShell from this folder:  powershell -ExecutionPolicy Bypass -File .\assemble-and-verify.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
foreach ($f in 'OpenJDK25U-jdk_x64_windows_hotspot_25.0.5.1_2.zip','OpenJDK25U-jdk_x64_windows_hotspot_25.0.5.1_2.msi','OpenJDK21U-jdk_x64_windows_hotspot_21.0.13.1_2.zip','OpenJDK21U-jdk_x64_windows_hotspot_21.0.13.1_2.msi') {
  if (-not (Test-Path $f)) {
    $out = [IO.File]::Create((Join-Path $PSScriptRoot $f))
    Get-ChildItem "$f.part-*" | Sort-Object Name | ForEach-Object { $b = [IO.File]::ReadAllBytes($_.FullName); $out.Write($b, 0, $b.Length) }
    $out.Close()
  }
}
$bad = 0
Get-Content SHA256SUMS | ForEach-Object {
  $hash, $name = $_ -split '\s+\*?', 2
  $actual = (Get-FileHash $name -Algorithm SHA256).Hash.ToLower()
  if ($actual -eq $hash) { "OK    $name" } else { "BAD   $name"; $bad++ }
}
if ($bad) { throw "$bad file(s) failed the checksum" }
