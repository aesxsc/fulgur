param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Output,
    [switch]$Installer,
    [switch]$Sdk
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

if ($Sdk -and $Installer) { throw 'SDK packages are distributed as ZIP archives.' }
$buildDir = (Resolve-Path -LiteralPath $Build).Path
$cache = Get-Content -LiteralPath (Join-Path $buildDir 'CMakeCache.txt')
function Get-CacheBool([string]$Key) {
    $entries = @($cache -cmatch "^${Key}:[A-Z]+=")
    if ($entries.Count -ne 1) { throw "Expected one $Key entry in CMakeCache.txt. Reconfigure and rebuild." }
    switch -Regex (($entries[0] -split '=', 2)[1]) {
        '^(ON|TRUE|YES|Y|1)$' { return 'ON' }
        '^(OFF|FALSE|NO|N|0)$' { return 'OFF' }
        default { throw "Invalid $Key in CMakeCache.txt. Reconfigure and rebuild." }
    }
}

function Assert-CacheBool([string]$Key, [string]$Expected) {
    if ((Get-CacheBool $Key) -ne $Expected) {
        throw "Release packages require -D$Key=$Expected. Reconfigure and rebuild."
    }
}

if ($cache -notcontains 'CMAKE_BUILD_TYPE:STRING=Release' -or
    ($cache -notcontains 'CMAKE_MSVC_RUNTIME_LIBRARY:UNINITIALIZED=MultiThreaded' -and
     $cache -notcontains 'CMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded')) {
    throw 'Use a single-config Release build with static MSVC runtime.'
}
$isCuda = (Get-CacheBool FULGUR_CUDA) -eq 'ON'
if ($Sdk -and $isCuda) {
    if ((Get-CacheBool BUILD_SHARED_LIBS) -eq 'ON') {
        throw 'Build the Windows software SDK with FULGUR_CUDA=OFF, or build the CUDA SDK with BUILD_SHARED_LIBS=OFF.'
    }
} else {
    $shared = if ($Sdk) { 'ON' } else { 'OFF' }
    Assert-CacheBool BUILD_SHARED_LIBS $shared
}
Assert-CacheBool FULGUR_BUILD_CLI ON
Assert-CacheBool FULGUR_ARCHIVE ON
if (-not ($cache | Where-Object { $_ -match '^FULGUR_LIBARCHIVE_LIBRARY:FILEPATH=.+\.lib$' })) {
    throw 'Use a matching static libarchive for release packages.'
}
$flavor = 'cpu'
if ($isCuda) {
    Assert-CacheBool FULGUR_CUDA_DEVICE_API ON
    Assert-CacheBool FULGUR_BWT ON
    if (-not ($cache -cmatch '^FULGUR_LIBCUBWT_SOURCE_DIR:PATH=.+')) {
        throw 'Build CUDA packages from libcubwt source to include its notices.'
    }
    if (-not ($cache | Where-Object { $_ -match '^FULGUR_CUDA_NOTICE:FILEPATH=.+' })) {
        throw 'Set FULGUR_CUDA_NOTICE to the CUDA Toolkit license.'
    }
    if ($cache -notcontains 'CMAKE_CUDA_RUNTIME_LIBRARY:STRING=Static' -and
        $cache -notcontains 'CMAKE_CUDA_RUNTIME_LIBRARY:UNINITIALIZED=Static' -and
        -not ($cache | Where-Object { $_ -match '^FULGUR_CUDA_RUNTIME_DLL:FILEPATH=.+\.dll$' })) {
        throw 'Set FULGUR_CUDA_RUNTIME_DLL to the matching redistributable runtime.'
    }
    $flavor = 'cuda'
}

$outputDir = (New-Item -ItemType Directory -Force -Path $Output).FullName
$config = Join-Path $buildDir 'CPackConfig.cmake'
$packageVersion = [regex]::Match((Get-Content -LiteralPath $config -Raw),
    'set\(CPACK_PACKAGE_VERSION "([^"\r\n]+)"\)').Groups[1].Value
if (!$packageVersion) { throw 'Missing package version in CPack configuration.' }
$name = "Fulgur-$packageVersion-windows-x64-$flavor"
if ($Sdk) { $name += '-sdk' }
$packageOptions = @()
if (!$Sdk) { $packageOptions += @('-D', "CPACK_INSTALL_CMAKE_PROJECTS=$buildDir;Fulgur;Runtime;/") }
$generators = @('ZIP')
if ($Installer) { $generators += 'NSIS64' }
foreach ($generator in $generators) {
    try {
        cpack --config $config -C Release -G $generator -B $outputDir `
            -D "CPACK_PACKAGE_FILE_NAME=$name" @packageOptions
        if ($LASTEXITCODE -ne 0) { throw "CPack $generator failed with exit code $LASTEXITCODE" }
    } catch {
        if ($generator -eq 'NSIS64') {
            $logPattern = Join-Path $outputDir '_CPack_Packages/*/NSIS64/NSISOutput.log'
            Get-Content -Path $logPattern -Tail 80 -ErrorAction SilentlyContinue | Write-Host
        }
        throw
    }
    $extension = if ($generator -eq 'ZIP') { 'zip' } else { 'exe' }
    & "$PSScriptRoot/check-windows-package.ps1" -Package (Join-Path $outputDir "$name.$extension")
}
