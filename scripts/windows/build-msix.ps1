<#
.SYNOPSIS
  Build the MamboTTS desktop app as an MSIX package for the Microsoft Store.

.DESCRIPTION
  Builds the release (frontend, server sidecar, Tauri shell with the `store`
  feature), lays out the package, indexes the logos with MakePri and packs it
  with MakeAppx. All the tools come with the Windows SDK, which the Rust MSVC
  toolchain already needs.

  Without -SelfSign the .msix is unsigned. That is what Partner Center wants:
  the Store signs the package itself. With -SelfSign it is signed with a local
  test certificate so it can be installed on this machine (add -Install).

  Identity values come from mambotts-desktop/src-tauri/msix/store-identity.json
  unless passed as parameters. Its defaults only work for a self-signed test;
  a Store upload needs the values from Partner Center (docs/windows-store.md).

.EXAMPLE
  # Local test: build, sign with a test certificate, install.
  # The certificate step needs an elevated PowerShell the first time.
  .\scripts\windows\build-msix.ps1 -SelfSign -Install

.EXAMPLE
  # Store upload, once store-identity.json holds the Partner Center values.
  .\scripts\windows\build-msix.ps1

.EXAMPLE
  # Repack without rebuilding, with the identity given inline.
  .\scripts\windows\build-msix.ps1 -SkipBuild `
    -IdentityName 12345MaxMelichov.MamboTTS `
    -Publisher 'CN=01234567-89AB-CDEF-0123-456789ABCDEF' `
    -PublisherDisplayName 'Max Melichov'
#>
[CmdletBinding()]
param(
    # Package/Identity/Name from Partner Center (Product identity page).
    [string]$IdentityName,
    # Package/Identity/Publisher from Partner Center, "CN=...".
    [string]$Publisher,
    # Package/Properties/PublisherDisplayName from Partner Center.
    [string]$PublisherDisplayName,
    # The reserved app name. Defaults to the config's displayName (MamboTTS).
    [string]$DisplayName,
    # Four-part version. Defaults to tauri.conf.json's version plus ".0"; the
    # Store requires the last part to be 0.
    [string]$Version,
    [string]$ConfigPath,
    # Where the layout and the .msix go. Defaults to <repo>\dist\msix.
    [string]$OutDir,
    # Reuse the existing release build and sidecar.
    [switch]$SkipBuild,
    # Sign with a self-signed certificate whose subject is the Publisher, and
    # trust it in LocalMachine\TrustedPeople (needs elevation once).
    [switch]$SelfSign,
    # Install the package after building (implies -SelfSign).
    [switch]$Install,
    # Keep Aptabase analytics if APTABASE_APP_KEY / APTABASE_BASE_URL are set.
    # Off by default: the Store build and its privacy policy assume none.
    [switch]$EnableAnalytics
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Target = 'x86_64-pc-windows-msvc'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Desktop = Join-Path $RepoRoot 'mambotts-desktop'
$TauriDir = Join-Path $Desktop 'src-tauri'
$MsixSrc = Join-Path $TauriDir 'msix'
$Binaries = Join-Path $TauriDir 'binaries'
$LocalTestPublisher = 'CN=MamboTTS Local Test'

if ($Install) { $SelfSign = $true }
if (-not $ConfigPath) { $ConfigPath = Join-Path $MsixSrc 'store-identity.json' }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot 'dist\msix' }

function Step([string]$Message) { Write-Host "==> $Message" -ForegroundColor Cyan }

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    Write-Host "+ $Exe $($Arguments -join ' ')" -ForegroundColor DarkGray
    # Windows PowerShell 5.1 turns a native tool's stderr into error records
    # once the script's output is redirected (`*> build.log`, `| Tee-Object`),
    # and under ErrorActionPreference Stop the first progress line cargo writes
    # there ("Compiling ...") ended the script. The exit code is the verdict.
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Exe @Arguments } finally { $ErrorActionPreference = $saved }
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with code $LASTEXITCODE" }
}

function Find-SdkTool([string]$Name) {
    $roots = @()
    $kitsRoot = $null
    try {
        $kitsRoot = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' -ErrorAction Stop).KitsRoot10
    } catch { }
    if ($kitsRoot) { $roots += (Join-Path $kitsRoot 'bin') }
    $roots += (Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin')
    foreach ($root in ($roots | Select-Object -Unique)) {
        if (-not (Test-Path $root)) { continue }
        $hit = Get-ChildItem -Path $root -Directory -Filter '10.*' -ErrorAction SilentlyContinue |
            Sort-Object { [version]$_.Name } -Descending |
            ForEach-Object { Join-Path $_.FullName "x64\$Name" } |
            Where-Object { Test-Path $_ } |
            Select-Object -First 1
        if ($hit) { return $hit }
    }
    $onPath = Get-Command $Name -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    throw "$Name not found. Install the Windows 10/11 SDK (Visual Studio Installer > Individual components > Windows 11 SDK)."
}

function Get-CargoTargetDir {
    Push-Location $RepoRoot
    try {
        $meta = & cargo metadata --format-version 1 --no-deps | ConvertFrom-Json
        return $meta.target_directory
    } finally { Pop-Location }
}

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

# ---------------------------------------------------------------- identity

Step 'Resolving package identity'
$config = $null
if (Test-Path $ConfigPath) { $config = Get-Content $ConfigPath -Raw | ConvertFrom-Json }
function From-Config([string]$Value, [string]$Key) {
    if ($Value) { return $Value }
    if ($config -and ($config.PSObject.Properties.Name -contains $Key)) { return [string]$config.$Key }
    return ''
}
$IdentityName = From-Config $IdentityName 'identityName'
$Publisher = From-Config $Publisher 'publisher'
$PublisherDisplayName = From-Config $PublisherDisplayName 'publisherDisplayName'
$DisplayName = From-Config $DisplayName 'displayName'
if (-not $DisplayName) { $DisplayName = 'MamboTTS' }

if ($IdentityName -notmatch '^[A-Za-z0-9.-]{3,50}$') {
    throw "IdentityName '$IdentityName' is not a valid package name (3-50 of A-Z a-z 0-9 . -)."
}
if ($Publisher -notmatch '^CN=') { throw "Publisher '$Publisher' must be a distinguished name starting with CN=." }
if (-not $PublisherDisplayName) { throw 'PublisherDisplayName is empty.' }
if (-not $SelfSign -and $Publisher -eq $LocalTestPublisher) {
    throw ("store-identity.json still holds the local-test identity. Put the Partner Center values in " +
        "$ConfigPath (or pass -IdentityName/-Publisher/-PublisherDisplayName), or add -SelfSign for a local test.")
}

if (-not $Version) {
    $tauriVersion = (Get-Content (Join-Path $TauriDir 'tauri.conf.json') -Raw | ConvertFrom-Json).version
    $core = ($tauriVersion -split '[-+]')[0]
    $Version = "$core.0"
}
if ($Version -notmatch '^\d+\.\d+\.\d+\.\d+$') { throw "Version '$Version' must have four numeric parts." }
if (-not $SelfSign -and $Version -notmatch '\.0$') { throw "The Store requires the last version part to be 0 (got $Version)." }

Write-Host "  Name:                 $IdentityName"
Write-Host "  Publisher:            $Publisher"
Write-Host "  PublisherDisplayName: $PublisherDisplayName"
Write-Host "  DisplayName:          $DisplayName"
Write-Host "  Version:              $Version"

$makeappx = Find-SdkTool 'makeappx.exe'
$makepri = Find-SdkTool 'makepri.exe'
$signtool = $null
if ($SelfSign) { $signtool = Find-SdkTool 'signtool.exe' }

# ---------------------------------------------------------------- build

$ortLib = Join-Path $RepoRoot 'crates\blue-rs\.ort\onnxruntime-win-x64-1.23.2\lib'
if (-not $SkipBuild) {
    Step 'Installing frontend dependencies'
    Push-Location $Desktop
    try { Invoke-Checked 'pnpm' @('install', '--frozen-lockfile') } finally { Pop-Location }

    Step 'Building the server sidecar and fetching ONNX Runtime'
    Push-Location $RepoRoot
    try { Invoke-Checked 'uv' @('run', 'scripts/pre_build.py', '--target', $Target) } finally { Pop-Location }

    Step 'Building the Tauri shell (store feature, no installer bundle)'
    $env:ORT_STRATEGY = 'system'
    $env:ORT_PREFER_DYNAMIC_LINK = '1'
    $env:ORT_LIB_LOCATION = $ortLib
    if (-not $EnableAnalytics) {
        Remove-Item Env:APTABASE_APP_KEY -ErrorAction SilentlyContinue
        Remove-Item Env:APTABASE_BASE_URL -ErrorAction SilentlyContinue
    }
    Push-Location $Desktop
    try {
        Invoke-Checked 'pnpm' @('exec', 'tauri', 'build', '--target', $Target, '--no-bundle', '--features', 'store')
    } finally { Pop-Location }
}

# ---------------------------------------------------------------- layout

Step 'Laying out the package'
$targetDir = Get-CargoTargetDir
$appExe = Join-Path $targetDir "$Target\release\mambotts.exe"
$sidecar = Join-Path $Binaries "mambotts-server-$Target.exe"
foreach ($required in @($appExe, $sidecar, (Join-Path $Binaries 'onnxruntime.dll'), (Join-Path $Binaries 'onnxruntime_providers_shared.dll'))) {
    if (-not (Test-Path $required)) { throw "Missing $required. Run without -SkipBuild first." }
}

$layout = Join-Path $OutDir 'layout'
if (Test-Path $layout) { Remove-Item $layout -Recurse -Force }
New-Item -ItemType Directory -Force -Path $layout | Out-Null

# Everything sits in the package root, as the NSIS install has it: Tauri's
# resource dir on Windows is the executable's folder, the app looks for the
# sidecar there (runner/binary.rs), and the sidecar loads ONNX Runtime from
# beside itself. A packaged process searches its own package before System32,
# so Windows' older System32\onnxruntime.dll cannot win.
Copy-Item $appExe (Join-Path $layout 'mambotts.exe')
Copy-Item $sidecar (Join-Path $layout 'mambotts-server.exe')
# The ONNX Runtime DLLs, plus dxcompiler.dll / dxil.dll when someone dropped
# them in for the opt-in DX12 GPU engine (docs/BUILDING.md).
Get-ChildItem -Path $Binaries -Filter '*.dll' | ForEach-Object { Copy-Item $_.FullName $layout }
Copy-Item (Join-Path $RepoRoot 'LICENSE') (Join-Path $layout 'LICENSE.txt')
Copy-Item (Join-Path $MsixSrc 'Assets') (Join-Path $layout 'Assets') -Recurse

function Escape-Xml([string]$s) { return [Security.SecurityElement]::Escape($s) }
$manifest = Get-Content (Join-Path $MsixSrc 'AppxManifest.xml.in') -Raw
$manifest = $manifest.Replace('{{IDENTITY_NAME}}', (Escape-Xml $IdentityName))
$manifest = $manifest.Replace('{{PUBLISHER}}', (Escape-Xml $Publisher))
$manifest = $manifest.Replace('{{PUBLISHER_DISPLAY_NAME}}', (Escape-Xml $PublisherDisplayName))
$manifest = $manifest.Replace('{{DISPLAY_NAME}}', (Escape-Xml $DisplayName))
$manifest = $manifest.Replace('{{VERSION}}', $Version)
if ($manifest -match '\{\{[A-Z_]+\}\}') { throw "Unfilled token in the manifest: $($Matches[0])" }
$manifestPath = Join-Path $layout 'AppxManifest.xml'
[IO.File]::WriteAllText($manifestPath, $manifest, (New-Object Text.UTF8Encoding $false))
[xml](Get-Content $manifestPath -Raw) | Out-Null  # well-formed or throw

# ---------------------------------------------------------------- resources.pri

Step 'Indexing the logos (resources.pri)'
$priConfig = Join-Path $OutDir 'priconfig.xml'
Invoke-Checked $makepri @('createconfig', '/cf', $priConfig, '/dq', 'en-US', '/pv', '10.0.0', '/o')
# The default config splits scale and language variants into resource packs,
# which only a bundle can carry. One .msix holds them all in resources.pri.
$priXml = [xml](Get-Content $priConfig -Raw)
foreach ($node in @($priXml.SelectNodes('//packaging'))) { [void]$node.ParentNode.RemoveChild($node) }
$priXml.Save($priConfig)
Invoke-Checked $makepri @('new', '/pr', $layout, '/cf', $priConfig, '/mn', $manifestPath, '/of', (Join-Path $layout 'resources.pri'), '/o')

# ---------------------------------------------------------------- pack

Step 'Packing'
$msix = Join-Path $OutDir "MamboTTS_${Version}_x64.msix"
if (Test-Path $msix) { Remove-Item $msix -Force }
Invoke-Checked $makeappx @('pack', '/d', $layout, '/p', $msix, '/o')

# ---------------------------------------------------------------- self-sign

if ($SelfSign) {
    Step "Signing with a self-signed certificate ($Publisher)"
    $cert = Get-ChildItem Cert:\CurrentUser\My |
        Where-Object { $_.Subject -eq $Publisher -and $_.NotAfter -gt (Get-Date) -and $_.HasPrivateKey } |
        Sort-Object NotAfter -Descending | Select-Object -First 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type Custom -Subject $Publisher `
            -KeyUsage DigitalSignature -FriendlyName 'MamboTTS MSIX local test' `
            -CertStoreLocation Cert:\CurrentUser\My `
            -TextExtension @('2.5.29.37={text}1.3.6.1.5.5.7.3.3', '2.5.29.19={text}')
        Write-Host "  created certificate $($cert.Thumbprint)"
    }
    $cer = Join-Path $OutDir 'MamboTTS-local-test.cer'
    Export-Certificate -Cert $cert -FilePath $cer | Out-Null

    $trusted = Get-ChildItem Cert:\LocalMachine\TrustedPeople | Where-Object { $_.Thumbprint -eq $cert.Thumbprint }
    if (-not $trusted) {
        if (Test-Admin) {
            Import-Certificate -FilePath $cer -CertStoreLocation Cert:\LocalMachine\TrustedPeople | Out-Null
            Write-Host '  trusted it in LocalMachine\TrustedPeople'
        } else {
            Write-Warning ("The test certificate is not trusted yet. In an elevated PowerShell run:`n" +
                "  Import-Certificate -FilePath '$cer' -CertStoreLocation Cert:\LocalMachine\TrustedPeople`n" +
                "or rerun this script elevated.")
        }
    }
    Invoke-Checked $signtool @('sign', '/fd', 'SHA256', '/sha1', $cert.Thumbprint, '/s', 'My', $msix)
}

# ---------------------------------------------------------------- install

if ($Install) {
    Step 'Installing'
    $vclibs = Get-AppxPackage -Name 'Microsoft.VCLibs.140.00.UWPDesktop' | Where-Object { $_.Architecture -eq 'X64' }
    if (-not $vclibs) {
        # The Store pulls this framework in by itself; a sideload has to add it.
        $vclibsPath = Join-Path $OutDir 'Microsoft.VCLibs.x64.14.00.Desktop.appx'
        Write-Host '  downloading the VCLibs framework package'
        Invoke-WebRequest -UseBasicParsing 'https://aka.ms/Microsoft.VCLibs.x64.14.00.Desktop.appx' -OutFile $vclibsPath
        Add-AppxPackage -Path $vclibsPath
    }
    $existing = Get-AppxPackage -Name $IdentityName
    if ($existing -and ([version]$existing.Version -ge [version]$Version)) {
        # A higher version upgrades in place and keeps LocalState (the
        # downloaded models); the same or a lower one has to be removed first.
        Write-Warning ("Removing the installed $($existing.PackageFullName), which also deletes its downloaded models. " +
            "Pass a higher -Version (for example $($Version -replace '\.\d+$', '.1')) next time to upgrade in place instead.")
        Remove-AppxPackage -Package $existing.PackageFullName
    }
    Add-AppxPackage -Path $msix -ForceApplicationShutdown
    $pkg = Get-AppxPackage -Name $IdentityName
    Write-Host "  installed $($pkg.PackageFullName)"
    Write-Host "  data folder: $env:LOCALAPPDATA\Packages\$($pkg.PackageFamilyName)\LocalState"
    Write-Host "  start it from the Start menu, or: explorer.exe shell:AppsFolder\$($pkg.PackageFamilyName)!MamboTTS"
}

Write-Host ''
Write-Host "MSIX: $msix" -ForegroundColor Green
if (-not $SelfSign) {
    Write-Host 'Unsigned, as Partner Center expects. Upload it under Packages in your submission.'
}
