# Installs a signed anet preview release on Windows for this account, with
# no administrator rights (specs/0147 TWI-9):
#
#   powershell -ExecutionPolicy Bypass -File install.ps1 [-Release <n>] [-Archive <anet-<n>-windows-x86_64.tar.gz>]
#
# Downloads the archive from the public release page (or takes one carried
# in with its .sha256 and .sig beside it), checks its SHA-256 and its Ed25519
# signature by Antinet's release workflow with the ssh-keygen that Windows
# ships, checks that the engine carries the release key pinned below, then
# installs it under %LOCALAPPDATA%\Programs\anet and puts it on this
# account's PATH. `anet run <model>` then sets up a personal site.
[CmdletBinding()]
param(
    [string]$Release = "",
    [string]$Archive = ""
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# Written by the release workflow, as in install.sh.
$PinnedReleaseKey = ""
$PinnedInstallerKey = ""

$PublicRepository = "antinet-ai/anet"
$PublicRepositoryPage = "https://github.com/antinet-ai/anet"
$Platform = "windows-x86_64"

function Fail([string]$Message) {
    Write-Error "install.ps1: $Message" -ErrorAction Continue
    exit 1
}

if (-not $PinnedReleaseKey -or -not $PinnedInstallerKey) {
    Fail "this copy carries no release keys; download install.ps1 from a release page of $PublicRepositoryPage"
}
if ([Environment]::Is64BitOperatingSystem -eq $false -or $env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    Fail "there is no anet release for this processor; the Windows preview is for x86-64"
}
$SshKeygen = Join-Path $env:WINDIR "System32\OpenSSH\ssh-keygen.exe"
if (-not (Test-Path $SshKeygen)) {
    $Found = Get-Command ssh-keygen -ErrorAction SilentlyContinue
    if (-not $Found) { Fail "ssh-keygen (Windows' OpenSSH client) is needed to check the release signature; add it under Settings, Optional features, OpenSSH Client" }
    $SshKeygen = $Found.Source
}
$Tar = Join-Path $env:WINDIR "System32\tar.exe"
if (-not (Test-Path $Tar)) { Fail "tar.exe, part of Windows 10 1803 and later, is needed to unpack the release" }

$Work = Join-Path ([IO.Path]::GetTempPath()) ("anet-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $Work | Out-Null
try {
    if ($Archive) {
        if (-not (Test-Path $Archive -PathType Leaf)) { Fail "$Archive is not a file" }
        $FileName = Split-Path $Archive -Leaf
        if ($FileName -notmatch "^anet-([1-9][0-9]*)-$Platform\.tar\.gz$") { Fail "$FileName is not an anet archive for $Platform" }
        $Release = $Matches[1]
        foreach ($Suffix in @("", ".sha256", ".sig")) {
            if (-not (Test-Path "$Archive$Suffix")) { Fail "$Archive$Suffix is missing; carry it in with the archive" }
            Copy-Item "$Archive$Suffix" $Work
        }
    } else {
        if (-not $Release) {
            $Latest = Invoke-RestMethod -UseBasicParsing "https://api.github.com/repos/$PublicRepository/releases?per_page=1"
            if (-not $Latest -or $Latest[0].tag_name -notmatch "^release-([1-9][0-9]*)$") { Fail "no release found on $PublicRepository" }
            $Release = $Matches[1]
        }
        if ($Release -notmatch "^[1-9][0-9]*$") { Fail "-Release must be a positive whole number, not $Release" }
        $FileName = "anet-$Release-$Platform.tar.gz"
        $Base = "$PublicRepositoryPage/releases/download/release-$Release"
        foreach ($Suffix in @("", ".sha256", ".sig")) {
            Invoke-WebRequest -UseBasicParsing -Uri "$Base/$FileName$Suffix" -OutFile (Join-Path $Work "$FileName$Suffix")
        }
    }
    $ArchivePath = Join-Path $Work $FileName

    $Expected = ((Get-Content (Join-Path $Work "$FileName.sha256") -Raw).Trim() -split "\s+")[0].ToLowerInvariant()
    $Actual = (Get-FileHash -Algorithm SHA256 $ArchivePath).Hash.ToLowerInvariant()
    if ($Actual -ne $Expected) { Fail "$FileName does not match its SHA-256; do not install it" }

    $AllowedSigners = Join-Path $Work "allowed_signers"
    Set-Content -Path $AllowedSigners -Value "anet-release $PinnedInstallerKey" -Encoding ascii
    $Verify = Start-Process -FilePath $SshKeygen -NoNewWindow -Wait -PassThru `
        -ArgumentList @("-Y", "verify", "-f", "`"$AllowedSigners`"", "-I", "anet-release", "-n", "anet-release", "-s", "`"$ArchivePath.sig`"") `
        -RedirectStandardInput $ArchivePath -RedirectStandardOutput (Join-Path $Work "verify.out") -RedirectStandardError (Join-Path $Work "verify.err")
    if ($Verify.ExitCode -ne 0) {
        Fail "$FileName was not signed by Antinet's release workflow, or this ssh-keygen is older than OpenSSH 8.1 ($((Get-Content (Join-Path $Work 'verify.err') -Raw)))"
    }
    Write-Host "install.ps1: $FileName carries the release workflow's signature"

    $Listing = & $Tar -tzf $ArchivePath
    if ($LASTEXITCODE -ne 0) { Fail "$FileName cannot be read" }
    $Folder = "anet-$Release-$Platform"
    foreach ($Entry in $Listing) {
        if ($Entry -match '(^[/\\]|^[A-Za-z]:|(^|[/\\])\.\.([/\\]|$))') { Fail "$FileName holds a path outside its folder" }
        if (($Entry -split '[/\\]')[0] -ne $Folder) { Fail "$FileName does not hold only $Folder/" }
    }
    & $Tar -C $Work -xzf $ArchivePath
    if ($LASTEXITCODE -ne 0) { Fail "$FileName cannot be unpacked" }

    $Unpacked = Join-Path $Work $Folder
    $Printed = (& (Join-Path $Unpacked "anet.exe") version) -join "`n"
    if ($LASTEXITCODE -ne 0) { Fail "the release does not verify: $Printed" }
    if ($Printed -notmatch "(?m)^release $Release \(") { Fail "the folder is not release ${Release}: $Printed" }
    if ($Printed -notmatch ("(?m)^release key " + [Regex]::Escape($PinnedReleaseKey) + "$")) {
        Fail "the release carries another release key than the one this script pins: $Printed"
    }

    $Root = Join-Path $env:LOCALAPPDATA "Programs\anet"
    $Releases = Join-Path $Root "releases"
    $Target = Join-Path $Releases $Release
    if (Test-Path $Target) {
        # Already installed, so this goes back or forward to it (specs/0165).
        $InstalledProgram = Join-Path $Target "anet.exe"
        if (-not (Test-Path $InstalledProgram)) { Fail "$Target exists and holds no anet.exe; remove that folder and run this again" }
        $Installed = (& $InstalledProgram version) -join "`n"
        if ($LASTEXITCODE -ne 0 -or $Installed -ne $Printed) {
            Fail "$Target exists and is not the release in ${FileName}; remove that folder and run this again: $Installed"
        }
    } else {
        New-Item -ItemType Directory -Force -Path $Releases | Out-Null
        Move-Item $Unpacked $Target
    }
    $Bin = Join-Path $Root "bin"
    # Removes the junction alone; a recursive removal can follow it into the
    # release it points at.
    if (Test-Path $Bin) { [System.IO.Directory]::Delete($Bin) }
    # A junction needs no administrator rights, unlike a symbolic link.
    New-Item -ItemType Junction -Path $Bin -Target $Target | Out-Null

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    if (($UserPath -split ";") -notcontains $Bin) {
        [Environment]::SetEnvironmentVariable("Path", ($UserPath.TrimEnd(";") + ";" + $Bin).TrimStart(";"), "User")
        Write-Host "install.ps1: added $Bin to this account's PATH; open a new terminal to use it"
    }
    & (Join-Path $Bin "anet.exe") version
    Write-Host "install.ps1: anet release $Release is installed for this account; chat with a model with: anet run qwen3:4b"
} finally {
    try {
        Remove-Item $Work -Recurse -Force
    } catch {
        Write-Warning "install.ps1: $Work could not be removed: $_"
    }
}
