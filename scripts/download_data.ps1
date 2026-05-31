Param(
    [string]$DataDir = $(if ($env:DATA_DIR) { $env:DATA_DIR } else { "./data" })
)

# Download datasets listed in WORKLOAD.md section 2 (Dataset).
#
# All datasets are ungated. Total disk: about 50 GB, mostly CelebV-HQ.

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-HfDownload {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    & hf @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "hf failed with exit code $LASTEXITCODE"
    }
}

function Format-ByteSize {
    param([double]$Bytes)

    $units = @("B", "KB", "MB", "GB", "TB")
    $size = $Bytes
    $unitIndex = 0

    while ($size -ge 1024 -and $unitIndex -lt ($units.Length - 1)) {
        $size = $size / 1024
        $unitIndex++
    }

    "{0:N1} {1}" -f $size, $units[$unitIndex]
}

$rawDir = Join-Path $DataDir "raw"
New-Item -ItemType Directory -Force -Path $rawDir | Out-Null

Write-Host "==> [1/4] CelebV-HQ (face videos, training pool)"
Invoke-HfDownload @(
    "download", "SwayStar123/CelebV-HQ",
    "--repo-type", "dataset",
    "--local-dir", (Join-Path $DataDir "raw/celebv-hq"),
    "--include", "0000[0-9]*.tar"
)

Write-Host "==> [2/4] HDTF (talking-head, eval pool)"
Invoke-HfDownload @(
    "download", "vinthony/HDTF",
    "--repo-type", "dataset",
    "--local-dir", (Join-Path $DataDir "raw/hdtf")
)

Write-Host "==> [3/4] Places365-256 (scene references)"
Invoke-HfDownload @(
    "download", "ljnlonoljpiljm/places365-256px",
    "--repo-type", "dataset",
    "--local-dir", (Join-Path $DataDir "raw/places365-256")
)

Write-Host "==> [4/4] LAION Aesthetics v2 (high-aesthetic refs)"
Invoke-HfDownload @(
    "download", "laion/aesthetics_v2_4.75",
    "--repo-type", "dataset",
    "--local-dir", (Join-Path $DataDir "raw/laion-aes-475")
)

$totalBytes = 0
if (Test-Path -LiteralPath $rawDir) {
    $measure = Get-ChildItem -LiteralPath $rawDir -Recurse -File | Measure-Object -Property Length -Sum
    if ($measure.Sum) {
        $totalBytes = $measure.Sum
    }
}

Write-Host ""
Write-Host ("Done. Total: {0}" -f (Format-ByteSize $totalBytes))
Write-Host ""
Write-Host "Next: run python -m scripts.make_eval_pairs to freeze 30 (video,ref) pairs."
