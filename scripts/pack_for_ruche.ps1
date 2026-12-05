# Packs the code, configs and locked WP01 release for Ruche (small; no data, no weights, no caches).
#   powershell -ExecutionPolicy Bypass -File scripts\pack_for_ruche.ps1
# The raw data subset is packed separately:  python -B -m wp09.pack_data
# Encoders are NOT packed: they are downloaded on the Ruche login node (python -B -m wp09.prefetch).
# tar, not Explorer zip (wrong names on Linux); the checksum file is written with LF.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$release = (Get-Content artifacts\wp01\CURRENT.json -Raw | ConvertFrom-Json).release
$items = @(
  "wp01", "wp02", "wp03", "wp04", "wp05", "wp06", "wp07", "wp07_repair", "wp09",
  "configs", "slurm", "tests", "status", "requirements-ruche.txt", ".gitattributes", "FEATURE_SCHEMA.json",
  "RUCHE_RUNBOOK.md", "PIPELINE.md",
  "artifacts\wp01\CURRENT.json", "artifacts\wp01\releases\$release", "artifacts\wp05"
)
foreach ($i in $items) { if (-not (Test-Path $i)) { throw "missing $i" } }
$crlf = Get-ChildItem slurm -File | Where-Object { [IO.File]::ReadAllText($_.FullName).Contains("`r") }
if ($crlf) { throw ("CRLF line endings break bash on Ruche: " + ($crlf.Name -join ", ") + " (convert to LF)") }
if (Test-Path "configs\wp09-freeze.json") { throw "remove configs\wp09-freeze.json: the freeze is made on Ruche after extraction" }
$out = "D:\Project14\transfer"
New-Item -ItemType Directory -Force $out | Out-Null
$tar = Join-Path $out "p14-code.tar.gz"
tar -czf $tar --exclude=__pycache__ --exclude=*.pyc @items
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
$hash = (Get-FileHash $tar -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$tar.sha256", "$hash  p14-code.tar.gz`n")
Write-Host ("code archive {0}: {1:N1} MB, sha256 {2}" -f $tar, ((Get-Item $tar).Length / 1MB), $hash)
