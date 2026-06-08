Param(
    [string]$DataDir = $(if ($env:DATA_DIR) { $env:DATA_DIR } else { "./data" }),
    [int]$MaxWorkers = $(if ($env:HF_MAX_WORKERS) { [int]$env:HF_MAX_WORKERS } else { 1 })
)

# Download datasets listed in WORKLOAD.md section 2 (Dataset).
#
# Disk use depends on the selected subsets: CelebV-HQ videos.tar, HDTF
# videos.zip, full Places365-256, and LAION metadata.

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-HfDownload {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    & hf @Arguments --max-workers $MaxWorkers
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
    "download", "SwayStar123/CelebV-HQ", "videos.tar",
    "--repo-type", "dataset",
    "--local-dir", (Join-Path $DataDir "raw/celebv-hq")
)

Write-Host "==> [2/4] HDTF (talking-head, eval pool)"
Invoke-HfDownload @(
    "download", "global-optima-research/HDTF", "videos.zip", "metadata.csv",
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

$requiredFiles = @(
    (Join-Path $DataDir "raw/celebv-hq/videos.tar"),
    (Join-Path $DataDir "raw/hdtf/videos.zip"),
    (Join-Path $DataDir "raw/hdtf/metadata.csv")
)
foreach ($required in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "expected downloaded file is missing: $required"
    }
    if ((Get-Item -LiteralPath $required).Length -le 0) {
        throw "expected downloaded file is empty: $required"
    }
}

Write-Host ""
Write-Host ("Done. Total: {0}" -f (Format-ByteSize $totalBytes))
Write-Host ""
Write-Host "Next: normalize/extract videos into data/source_videos/{train,eval,demo}/ and curate references into data/references/."
Write-Host "Then run python -m scripts.make_eval_pairs to freeze 30 (video,ref) pairs."
