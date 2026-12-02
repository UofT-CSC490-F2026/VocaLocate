# Install VocaLocate for the current Windows user.
#
#   powershell -ExecutionPolicy Bypass -File install_windows.ps1 -Wheels <dir with the two .whl> [-Models <dir>] [-Python <python.exe>] [-Autostart]
#
# Creates %LOCALAPPDATA%\VocaLocate\venv (reusing the base Python's torch via --system-site-packages),
# installs the vocalocate-pipeline and vocalocate-demo wheels, optionally imports trained models
# (*.pt + fusion.json, e.g. a run's lake\models\vis), adds a Start-menu shortcut and, with -Autostart,
# starts the background server at sign-in. Re-running it upgrades in place.
#
# Build the two wheels from the repo root with:  py -3.12 -m pip wheel --no-deps ./pipeline ./demo -w wheels
# Needs Python 3.11 or newer. Without -Python it uses `python` from PATH, or else `py -3`, whichever is
# 3.11+; to pick one yourself pass -Python (find its path with: py -3.12 -c "import sys; print(sys.executable)").
# The wheels and the Python version are checked before anything is written.
param(
    [Parameter(Mandatory = $true)][string]$Wheels,
    [string]$Models = "",
    [string]$Python = "",
    [switch]$Autostart
)
$ErrorActionPreference = "Stop"

# Print to stderr unwrapped (so the message stays readable when the output is captured) and stop.
function Stop-Install([string]$message) {
    [Console]::Error.WriteLine("error: $message")
    exit 1
}

# -- the two wheels --------------------------------------------------------------------------------
$buildHint = "Build them from the repo root with:  py -3.12 -m pip wheel --no-deps ./pipeline ./demo -w wheels"
if (-not (Test-Path -LiteralPath $Wheels -PathType Container)) {
    Stop-Install "the -Wheels folder '$Wheels' does not exist. $buildHint"
}
$pipeline = Get-ChildItem -LiteralPath $Wheels -Filter "vocalocate_pipeline-*.whl" | Select-Object -First 1
$demo = Get-ChildItem -LiteralPath $Wheels -Filter "vocalocate_demo-*.whl" | Select-Object -First 1
$missing = @()
if (-not $pipeline) { $missing += "vocalocate_pipeline-*.whl" }
if (-not $demo) { $missing += "vocalocate_demo-*.whl" }
if ($missing.Count -gt 0) { Stop-Install "no $($missing -join ' or ') in '$Wheels'. $buildHint" }

# -- Python 3.11+ ----------------------------------------------------------------------------------
# Returns @{Version; Exe} for a Python command, or $null if it does not run.
function Get-PythonInfo([string]$exe, [string[]]$pre) {
    try { $out = @(& $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2]); print(sys.executable)" 2>$null) }
    catch { return $null }
    if ($LASTEXITCODE -ne 0 -or $out.Count -lt 2) { return $null }
    $version = $null
    if (-not [version]::TryParse(([string]$out[0]).Trim(), [ref]$version)) { return $null }
    return @{ Version = $version; Exe = ([string]$out[1]).Trim() }
}
if ($Python) { $tries = @(@{ Exe = $Python; Pre = @() }) }
else { $tries = @(@{ Exe = "python"; Pre = @() }, @{ Exe = "py"; Pre = @("-3") }) }
$found = $null
$seen = @()
foreach ($t in $tries) {
    $name = (@($t.Exe) + $t.Pre) -join " "
    $info = Get-PythonInfo $t.Exe $t.Pre
    if (-not $info) { $seen += "'$name' did not run"; continue }
    if ($info.Version -ge [version]"3.11") { $found = $info; break }
    $seen += "'$name' is Python $($info.Version)"
}
if (-not $found) {
    Stop-Install ("VocaLocate needs Python 3.11 or newer, but $($seen -join ' and '). Install Python 3.12 from " +
        "python.org and pass -Python with its path, e.g. the output of:  py -3.12 -c `"import sys; print(sys.executable)`"")
}
$Python = $found.Exe

$homeDir = Join-Path $env:LOCALAPPDATA "VocaLocate"
$venv = Join-Path $homeDir "venv"
New-Item -ItemType Directory -Force $homeDir | Out-Null
if (-not (Test-Path "$venv\Scripts\python.exe")) {
    & $Python -m venv --system-site-packages $venv
    if ($LASTEXITCODE -ne 0) { Stop-Install "creating the venv in $venv with $Python failed; see the message above." }
}
$py = "$venv\Scripts\python.exe"
& $py -m pip install -q --disable-pip-version-check --force-reinstall --no-deps $pipeline.FullName $demo.FullName
if ($LASTEXITCODE -ne 0) { Stop-Install "installing the VocaLocate wheels failed; see the pip message above." }
& $py -m pip install -q --disable-pip-version-check $pipeline.FullName "$($demo.FullName)[text]"
if ($LASTEXITCODE -ne 0) { Stop-Install "installing the VocaLocate dependencies failed; see the pip message above." }

if ($Models) {
    # Refuse a folder whose files no longer match its manifest.json, or whose fusion.json was tuned on
    # other checkpoints; the app's "Import models" applies the same checks (see demo/README.md).
    & $py -m vocalocate_demo.cli release $Models | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "The models in $Models failed verification; see the message above." }
    $dest = Join-Path $homeDir "lake\models\installed"
    New-Item -ItemType Directory -Force $dest | Out-Null
    Copy-Item (Join-Path $Models "*.pt") $dest -Force
    foreach ($f in "fusion.json", "manifest.json") {
        $src = Join-Path $Models $f
        if (Test-Path $src) { Copy-Item $src $dest -Force } else { Remove-Item (Join-Path $dest $f) -ErrorAction SilentlyContinue }
    }
}

& $py -m vocalocate_demo.desktop --install-shortcut
if ($Autostart) {
    & $py -c "from vocalocate_demo import desktop as d; h=d.home(); p=d.enable_autostart(h); s=d.load_settings(h); s['autostart']=True; d.save_settings(h,s); print('autostart:', p)"
}
Write-Output "VocaLocate installed in $venv"
