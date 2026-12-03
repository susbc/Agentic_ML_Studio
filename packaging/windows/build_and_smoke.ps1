param (
    [Parameter(Mandatory=$true)][string]$Bundle,
    [Parameter(Mandatory=$true)][string]$Output
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Version = (Get-Content -Raw (Join-Path $Root 'VERSION')).Trim()
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "Invalid VERSION: $Version" }
if (-not (Test-Path (Join-Path $Bundle 'agentic-ml-studio.exe'))) { throw 'Frozen executable missing' }
$Bundle = (Resolve-Path $Bundle).Path
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$Setup = Join-Path (Resolve-Path $Output).Path "agentic-ml-studio-$Version-windows-x64.exe"
$Compiler = (Get-Command makensis.exe -ErrorAction SilentlyContinue).Source
if (-not $Compiler) { $Compiler = Join-Path ${env:ProgramFiles(x86)} 'NSIS\makensis.exe' }
if (-not (Test-Path $Compiler)) { throw 'NSIS compiler was not found' }
& $Compiler '/WX' "/DAPP_VERSION=$Version" "/DOUTPUT_FILE=$Setup" "/DLICENSE_FILE=$Root\LICENSE" `
    "/DBUNDLE_DIR=$Bundle" (Join-Path $PSScriptRoot 'setup.nsi')
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Setup)) { throw 'Installer creation failed' }

$Installed = Join-Path $env:LOCALAPPDATA 'Programs\Agentic ML Studio'
if (Test-Path $Installed) { throw 'Refusing smoke against an existing installation' }
$Process = Start-Process -FilePath $Setup -ArgumentList '/S' -Wait -PassThru
if ($Process.ExitCode -ne 0) { throw "Installer failed: $($Process.ExitCode)" }
try {
    $Binary = Join-Path $Installed 'agentic-ml-studio.exe'
    python (Join-Path $Root 'packaging\smoke.py') $Binary
    if ($LASTEXITCODE -ne 0) { throw "Installed app smoke failed: $LASTEXITCODE" }
} finally {
    $Uninstaller = Join-Path $Installed 'Uninstall.exe'
    if (Test-Path $Uninstaller) {
        $Process = Start-Process -FilePath $Uninstaller -ArgumentList '/S' -Wait -PassThru
        if ($Process.ExitCode -ne 0) { throw "Uninstall smoke failed: $($Process.ExitCode)" }
    }
}
if (Test-Path (Join-Path $Installed 'agentic-ml-studio.exe')) { throw 'Uninstaller left the installed executable behind' }
