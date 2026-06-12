Param(
    [string]$DataDir = $(if ($env:DATA_DIR) { $env:DATA_DIR } else { "./data" }),
    [int]$MaxWorkers = $(if ($env:HF_MAX_WORKERS) { [int]$env:HF_MAX_WORKERS } else { 1 })
)

# Download datasets listed in WORKLOAD.md section 2 (Dataset).
#
# Pulls the general source families (DAVIS + a UCF101 subset here; others print
# manual instructions), an optional face subset (CelebV-HQ, HDTF), and reference
# images (Places365-256, LAION). General + face sources are best-effort; refs are
# required. Opt out of general sources with WITH_GENERAL_SOURCES=0.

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

$WithGeneral = $(if ($env:WITH_GENERAL_SOURCES) { $env:WITH_GENERAL_SOURCES } else { "1" })

function Write-Warn { param([string]$Message) Write-Warning $Message }

if ($WithGeneral -eq "1") {
    Write-Host "==> [general] DAVIS 2017 (animal/object/scene; frame folders) -> data/raw/davis"
    $davisDir = Join-Path $DataDir "raw/davis"
    if (Test-Path -LiteralPath (Join-Path $davisDir "JPEGImages")) {
        Write-Host "    DAVIS already present, skipping."
    }
    else {
        New-Item -ItemType Directory -Force -Path $davisDir | Out-Null
        $davisZip = Join-Path $davisDir "davis.zip"
        try {
            Invoke-WebRequest -Uri "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip" -OutFile $davisZip
            Expand-Archive -LiteralPath $davisZip -DestinationPath $davisDir -Force
            Remove-Item -LiteralPath $davisZip -Force
        }
        catch {
            Write-Warn "DAVIS download/extract failed; fetch manually into $davisDir"
        }
    }

    Write-Host "==> [general] UCF101 subset (human action; videos) -> data/raw/ucf101"
    try {
        Invoke-HfDownload @(
            "download", "sayakpaul/ucf101-subset",
            "--repo-type", "dataset",
            "--local-dir", (Join-Path $DataDir "raw/ucf101")
        )
    }
    catch {
        Write-Warn "UCF101 subset HF download failed; place .avi/.mp4 under (raw/ucf101)"
    }

    $manual = [ordered]@{
        "kinetics" = "Kinetics-700 (human action). Use the official downloader or an HF subset; place clips under"
        "aist"     = "AIST++ dance. Fetch from google.github.io/aistplusplus_dataset; place .mp4 clips under"
        "ytvos"    = "YouTube-VOS (frame folders). Register at youtube-vos.org; place per-clip JPEG folders under"
        "pexels"   = "Pexels stock. Set PEXELS_API_KEY and pull clips, or hand-download into"
        "pixabay"  = "Pixabay stock. Set PIXABAY_API_KEY and pull clips, or hand-download into"
    }
    foreach ($name in $manual.Keys) {
        $dir = Join-Path $DataDir "raw/$name"
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        Write-Host ("    NOTE: {0} {1}/" -f $manual[$name], $dir)
    }
}

Write-Host "==> [face-subset] CelebV-HQ (single root-level videos.tar)"
try {
    Invoke-HfDownload @(
        "download", "SwayStar123/CelebV-HQ", "videos.tar",
        "--repo-type", "dataset",
        "--local-dir", (Join-Path $DataDir "raw/celebv-hq")
    )
}
catch { Write-Warn "CelebV-HQ download failed (optional face subset)" }

Write-Host "==> [face-subset] HDTF (talking-head)"
try {
    Invoke-HfDownload @(
        "download", "global-optima-research/HDTF", "videos.zip", "metadata.csv",
        "--repo-type", "dataset",
        "--local-dir", (Join-Path $DataDir "raw/hdtf")
    )
}
catch { Write-Warn "HDTF download failed (optional face subset)" }

Write-Host "==> [refs] Places365-256 (scene references)"
Invoke-HfDownload @(
    "download", "ljnlonoljpiljm/places365-256px",
    "--repo-type", "dataset",
    "--local-dir", (Join-Path $DataDir "raw/places365-256")
)

Write-Host "==> [refs] LAION Aesthetics v2 (high-aesthetic refs)"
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
Write-Host "Next: uv run python -m scripts.normalize_data --data-root $DataDir"
Write-Host "Then: uv run python -m scripts.make_eval_pairs --freeze   # general v2 eval set"
