param (
    [Parameter(Mandatory=$true)][string]$Bundle,
    [Parameter(Mandatory=$true)][string]$Output,
    [ValidateSet('All', 'ExportUninstaller', 'Sign', 'Build', 'Smoke')][string]$Stage = 'All',
    [string]$SigningDirectory,
    [ValidateSet('Bundle', 'Installer')][string]$SigningPhase,
    [switch]$RequireSignature,
    [string]$SignerThumbprint = $env:WINDOWS_SIGNER_THUMBPRINT,
    [string]$TimestampUrl = $env:WINDOWS_SIGNING_TIMESTAMP_URL
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Version = (Get-Content -Raw (Join-Path $Root 'VERSION')).Trim()
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "Invalid VERSION: $Version" }
$Bundle = (Resolve-Path $Bundle).Path
$Launcher = Join-Path $Bundle 'agentic-ml-studio.exe'
if (-not (Test-Path -LiteralPath $Launcher -PathType Leaf)) { throw 'Frozen executable missing' }
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$Setup = Join-Path (Resolve-Path $Output).Path "agentic-ml-studio-$Version-windows-x64.exe"

if ($SignerThumbprint) {
    $SignerThumbprint = ($SignerThumbprint -replace '\s', '').ToUpperInvariant()
    if ($SignerThumbprint -notmatch '^[A-F0-9]{40}$') { throw 'Invalid Windows signing certificate thumbprint' }
}

function Get-UninstallerPath {
    if (-not $SigningDirectory) { throw 'Pass a signing directory for the exported uninstaller' }
    New-Item -ItemType Directory -Force -Path $SigningDirectory | Out-Null
    return Join-Path (Resolve-Path $SigningDirectory).Path 'Uninstall.exe'
}

function Invoke-Nsis([string]$Installer, [string[]]$Defines = @()) {
    $Compiler = (Get-Command makensis.exe -ErrorAction SilentlyContinue).Source
    if (-not $Compiler) { $Compiler = Join-Path ${env:ProgramFiles(x86)} 'NSIS\makensis.exe' }
    if (-not (Test-Path -LiteralPath $Compiler -PathType Leaf)) { throw 'NSIS compiler was not found' }
    $CompilerArgs = @('/WX', "/DAPP_VERSION=$Version", "/DOUTPUT_FILE=$Installer", "/DLICENSE_FILE=$Root\LICENSE",
        "/DBUNDLE_DIR=$Bundle") + $Defines + (Join-Path $PSScriptRoot 'setup.nsi')
    & $Compiler @CompilerArgs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $Installer -PathType Leaf)) {
        throw 'Installer creation failed'
    }
}

function Confirm-SignedFile([string]$File, [string]$ExpectedPublisher = '') {
    $Signature = Get-AuthenticodeSignature -LiteralPath $File
    if ($Signature.Status -ne 'Valid' -or $Signature.SignatureType -ne 'Authenticode' -or
        -not $Signature.SignerCertificate -or -not $Signature.TimeStamperCertificate) {
        throw "Expected a trusted timestamped Authenticode signature on $(Split-Path -Leaf $File) ($($Signature.Status))"
    }
    if ($SignerThumbprint -and $Signature.SignerCertificate.Thumbprint -ne $SignerThumbprint) {
        throw "Unexpected signing certificate on $(Split-Path -Leaf $File)"
    }
    $Publisher = $Signature.SignerCertificate.Subject
    if (-not $Publisher -or ($ExpectedPublisher -and $Publisher -cne $ExpectedPublisher)) {
        throw "Unexpected Authenticode publisher on $(Split-Path -Leaf $File)"
    }
    return $Publisher
}

function Get-SignTool {
    $Tool = (Get-Command signtool.exe -ErrorAction SilentlyContinue).Source
    if ($Tool) { return $Tool }
    $Sdk = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    if (Test-Path -LiteralPath $Sdk -PathType Container) {
        $Versions = Get-ChildItem -LiteralPath $Sdk -Directory | Where-Object Name -Match '^\d+\.\d+\.\d+\.\d+$' |
            Sort-Object { [version]$_.Name } -Descending
        foreach ($SdkVersion in $Versions) {
            $Tool = Join-Path $SdkVersion.FullName 'x64\signtool.exe'
            if (Test-Path -LiteralPath $Tool -PathType Leaf) { return $Tool }
        }
    }
    throw 'Windows SDK SignTool was not found'
}

if ($Stage -eq 'ExportUninstaller') {
    $Uninstaller = Get-UninstallerPath
    $Exporter = Join-Path (Split-Path -Parent $Uninstaller) 'export-uninstaller.exe'
    Invoke-Nsis -Installer $Exporter -Defines @("/DEXPORT_UNINSTALLER=$Uninstaller")
    if (-not (Test-Path -LiteralPath $Uninstaller -PathType Leaf)) { throw 'Uninstaller export failed' }
    return
}

if ($Stage -eq 'Sign') {
    if (-not $SignerThumbprint -or -not $SigningPhase) { throw 'Store signing requires a certificate thumbprint and signing phase' }
    if (-not $TimestampUrl) { $TimestampUrl = 'http://timestamp.digicert.com' }
    $TimestampUri = [uri]$TimestampUrl
    if (-not $TimestampUri.IsAbsoluteUri -or $TimestampUri.Scheme -notin @('http', 'https') -or $TimestampUri.UserInfo) {
        throw 'Expected a public HTTP(S) RFC 3161 timestamp URL'
    }
    $Certificate = Get-Item -LiteralPath "Cert:\CurrentUser\My\$SignerThumbprint"
    if (-not $Certificate.HasPrivateKey) { throw 'The requested certificate has no accessible private key' }
    $Tool = Get-SignTool
    $Files = if ($SigningPhase -eq 'Bundle') { @($Launcher, (Get-UninstallerPath)) } else { @($Setup) }
    foreach ($File in $Files) {
        & $Tool sign /q /s My /sha1 $SignerThumbprint /fd SHA256 /tr $TimestampUrl /td SHA256 $File
        if ($LASTEXITCODE -ne 0) { throw "SignTool failed for $(Split-Path -Leaf $File)" }
        [void](Confirm-SignedFile $File)
    }
    return
}

if ($Stage -eq 'All' -and $RequireSignature) { throw 'Signed installers require separate Build and Smoke stages' }
if ($Stage -in @('All', 'Build')) {
    $Defines = @()
    if ($RequireSignature) {
        $Publisher = Confirm-SignedFile $Launcher
        $Uninstaller = Get-UninstallerPath
        [void](Confirm-SignedFile $Uninstaller $Publisher)
        $Defines += "/DSIGNED_UNINSTALLER=$Uninstaller"
    }
    Invoke-Nsis -Installer $Setup -Defines $Defines
    if ($Stage -eq 'Build') { return }
}

if ($RequireSignature) {
    $Publisher = Confirm-SignedFile $Launcher
    [void](Confirm-SignedFile $Setup $Publisher)
}

$Installed = Join-Path $env:LOCALAPPDATA 'Programs\Agentic ML Studio'
if (Test-Path $Installed) { throw 'Refusing smoke against an existing installation' }
$Process = Start-Process -FilePath $Setup -ArgumentList '/S' -Wait -PassThru
if ($Process.ExitCode -ne 0) { throw "Installer failed: $($Process.ExitCode)" }
$Binary = Join-Path $Installed 'agentic-ml-studio.exe'
$Uninstaller = Join-Path $Installed 'Uninstall.exe'
$CanUninstall = -not $RequireSignature
try {
    if ($RequireSignature) {
        [void](Confirm-SignedFile $Uninstaller $Publisher)
        $CanUninstall = $true
        [void](Confirm-SignedFile $Binary $Publisher)
    }
    python (Join-Path $Root 'packaging\smoke.py') $Binary
    if ($LASTEXITCODE -ne 0) { throw "Installed app smoke failed: $LASTEXITCODE" }
} finally {
    if ($CanUninstall -and (Test-Path -LiteralPath $Uninstaller -PathType Leaf)) {
        $Process = Start-Process -FilePath $Uninstaller -ArgumentList '/S' -Wait -PassThru
        if ($Process.ExitCode -ne 0) { throw "Uninstall smoke failed: $($Process.ExitCode)" }
    }
}
if (Test-Path (Join-Path $Installed 'agentic-ml-studio.exe')) { throw 'Uninstaller left the installed executable behind' }
