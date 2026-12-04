param(
    [switch]$Clean,
    [switch]$SkipArchive,
    [switch]$SkipSmoke,
    [switch]$RequireClean,
    [switch]$BundleUv,
    [string]$UvExe = "",
    [string]$FfmpegExe = "",
    [string]$FfprobeExe = "",
    [string]$SpecPath = "packaging/jav-sub-setup.spec",
    [string]$OutputDir = "dist/release-assets",
    [string]$ArchiveName = "jav-sub-windows-x64.zip"
)

# Strictly ASCII-only for Windows PowerShell 5.1 compatibility.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$PayloadRoot = Join-Path $Root "dist/setup-payload"
$Payload = Join-Path $PayloadRoot "jav-sub"
$WorkPath = Join-Path $Root "build/jav-sub-setup"

function Move-BuildArtifactToRm {
    param(
        [string]$Path,
        [string]$Label
    )
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }
    $Resolved = (Resolve-Path -LiteralPath $Path).Path
    $RootPrefix = $Root.Path.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    if (-not $Resolved.StartsWith($RootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Build artifacts must be inside the project directory."
    }
    $RmRoot = Join-Path $Root "dev/rm"
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $ArchiveRoot = Join-Path $RmRoot "$($Stamp)_$Label-$([Guid]::NewGuid().ToString('N'))"
    $Destination = [IO.Path]::GetFullPath((Join-Path $ArchiveRoot $Resolved.Substring($RootPrefix.Length)))
    if (-not $Destination.StartsWith($RootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Build archive must be inside the project directory."
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    Move-Item -LiteralPath $Resolved -Destination $Destination
    Write-Host "Moved old build artifact to $Destination"
}

function Resolve-Tool {
    param(
        [string]$Override,
        [string]$Name,
        [string]$Hint
    )
    if ($Override) {
        return (Resolve-Path $Override).Path
    }
    $Found = Get-Command $Name -ErrorAction SilentlyContinue
    if (-not $Found) {
        throw "$Name not found. $Hint"
    }
    if ($Found.Source) {
        return $Found.Source
    }
    return $Found.Name
}

[void](Resolve-Tool -Override "" -Name "uv" `
    -Hint "Install uv, then run 'uv sync --frozen' in the repository root.")

$UvSource = ""
if ($BundleUv) {
    $UvSource = Resolve-Tool -Override $UvExe -Name "uv.exe" `
        -Hint "Install uv or pass -UvExe with the full path."
}

$FfmpegSource = Resolve-Tool -Override $FfmpegExe -Name "ffmpeg.exe" `
    -Hint "Install FFmpeg (e.g. winget install Gyan.FFmpeg) or pass -FfmpegExe."
$FfprobeSource = Resolve-Tool -Override $FfprobeExe -Name "ffprobe.exe" `
    -Hint "Install FFmpeg (e.g. winget install Gyan.FFmpeg) or pass -FfprobeExe."
$FfmpegDir = Split-Path -Parent $FfmpegSource

if ($Clean) {
    & uv run --no-sync python -m PyInstaller --noconfirm --clean --workpath $WorkPath $SpecPath
} else {
    & uv run --no-sync python -m PyInstaller --noconfirm --workpath $WorkPath $SpecPath
}
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$EntryExe = Join-Path $Root "dist/jav-sub.exe"
if (-not (Test-Path $EntryExe)) {
    throw "Build finished but executable was not found: $EntryExe"
}

Move-BuildArtifactToRm $Payload "dist-jav-sub-setup-payload"
New-Item -ItemType Directory -Force -Path $Payload | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Payload "bin") | Out-Null

Move-Item -LiteralPath $EntryExe -Destination (Join-Path $Payload "jav-sub.exe") -Force
if ($UvSource) {
    Copy-Item -LiteralPath $UvSource -Destination (Join-Path $Payload "uv.exe") -Force
}

Copy-Item -LiteralPath $FfmpegSource -Destination (Join-Path $Payload "bin") -Force
Copy-Item -LiteralPath $FfprobeSource -Destination (Join-Path $Payload "bin") -Force
$FfmpegDllPatterns = @(
    "avcodec-*.dll",
    "avdevice-*.dll",
    "avfilter-*.dll",
    "avformat-*.dll",
    "avutil-*.dll",
    "postproc-*.dll",
    "swresample-*.dll",
    "swscale-*.dll"
)
foreach ($Pattern in $FfmpegDllPatterns) {
    Get-ChildItem -Path $FfmpegDir -Filter $Pattern -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $Payload "bin") -Force
    }
}

foreach ($Item in @("launcher.py", "pyproject.toml", "uv.lock")) {
    $Source = Join-Path $Root $Item
    if (-not (Test-Path -LiteralPath $Source)) {
        throw "Missing $Item. Run 'uv sync' in the repository root before building."
    }
    Copy-Item -LiteralPath $Source -Destination $Payload -Force
}
Copy-Item -LiteralPath (Join-Path $Root "packaging/setup-readme.txt") `
    -Destination (Join-Path $Payload "README.txt") -Force
Copy-Item -LiteralPath (Join-Path $Root "packaging/jav-sub-cli.cmd") `
    -Destination (Join-Path $Payload "jav-sub-cli.cmd") -Force

$SrcDestination = Join-Path $Payload "src"
$SrcRoot = (Resolve-Path -LiteralPath (Join-Path $Root "src")).Path
Get-ChildItem -LiteralPath $SrcRoot -File -Recurse -Force | Where-Object {
    $_.FullName -notmatch '[\\/]__pycache__[\\/]' -and $_.Extension -notin @('.pyc', '.pyo')
} | ForEach-Object {
    $Relative = $_.FullName.Substring($SrcRoot.Length + 1)
    $Destination = Join-Path $SrcDestination $Relative
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    Copy-Item -LiteralPath $_.FullName -Destination $Destination
}

if (-not $SkipSmoke) {
    & (Join-Path $Payload "jav-sub.exe") --help | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Built executable failed --help smoke check (exit code $LASTEXITCODE)."
    }
}

& uv run --no-sync python "packaging/write_release_index.py" --payload $Payload
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$SizeMb = [math]::Round(
    ((Get-ChildItem -Path $Payload -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "Payload: $Payload ($SizeMb MB)"

$TempManifestDir = ""
if ($SkipArchive) {
    $ManifestPath = Join-Path $OutputDir "setup-manifest.json"
} else {
    $TempManifestDir = Join-Path ([IO.Path]::GetTempPath()) ("jav-sub-setup-manifest-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $TempManifestDir | Out-Null
    $ManifestPath = Join-Path $TempManifestDir "setup-manifest.json"
}

try {
    $ManifestArgs = @("--dist", $Payload, "--output", $ManifestPath)
    if ($RequireClean) {
        $ManifestArgs += "--require-clean"
    }
    & uv run --no-sync python "packaging/record_release_manifest.py" @ManifestArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    if ($SkipArchive) {
        Write-Host "DONE (archive skipped)"
        exit 0
    }

    & uv run --no-sync python "packaging/archive_release.py" `
        --source $Payload --output $OutputDir --manifest $ManifestPath --name $ArchiveName
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} finally {
    if ($TempManifestDir -and (Test-Path -LiteralPath $TempManifestDir)) {
        Remove-Item -LiteralPath $TempManifestDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "DONE: verified release generation saved under $OutputDir"
