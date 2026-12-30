param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Output,
    [string]$CudaBuild,
    [switch]$Sdk
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$buildDir = (Resolve-Path -LiteralPath $Build).Path
$cache = Get-Content -LiteralPath (Join-Path $buildDir 'CMakeCache.txt')
function Get-CacheBool([string[]]$CacheLines, [string]$Key) {
    $entries = @($CacheLines -cmatch "^${Key}:[A-Z]+=")
    if ($entries.Count -ne 1) { throw "Expected one $Key entry in CMakeCache.txt. Reconfigure and rebuild." }
    switch -Regex (($entries[0] -split '=', 2)[1]) {
        '^(ON|TRUE|YES|Y|1)$' { return 'ON' }
        '^(OFF|FALSE|NO|N|0)$' { return 'OFF' }
        default { throw "Invalid $Key in CMakeCache.txt. Reconfigure and rebuild." }
    }
}

function Assert-CacheBool([string[]]$CacheLines, [string]$Key, [string]$Expected) {
    if ((Get-CacheBool $CacheLines $Key) -ne $Expected) {
        throw "Release packages require -D$Key=$Expected. Reconfigure and rebuild."
    }
}

function Update-Sha256Sums([string]$OutDir, [string]$FileName) {
    $hash = (Get-FileHash -LiteralPath (Join-Path $OutDir $FileName) -Algorithm SHA256).Hash.ToLowerInvariant()
    $sumsPath = Join-Path $OutDir 'SHA256SUMS'
    $lines = @()
    if (Test-Path -LiteralPath $sumsPath) {
        $lines = @(Get-Content -LiteralPath $sumsPath | Where-Object { $_ -and (-not $_.EndsWith("  $FileName")) })
    }
    $lines += "$hash  $FileName"
    $sorted = @($lines | Sort-Object { ($_ -split '  ', 2)[1] })
    [System.IO.File]::WriteAllText($sumsPath, (($sorted -join "`n") + "`n"), [System.Text.UTF8Encoding]::new($false))
}

if ($cache -notcontains 'CMAKE_BUILD_TYPE:STRING=Release' -or
    ($cache -notcontains 'CMAKE_MSVC_RUNTIME_LIBRARY:UNINITIALIZED=MultiThreaded' -and
     $cache -notcontains 'CMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded')) {
    throw 'Use a single-config Release build with static MSVC runtime.'
}

$isCuda = (Get-CacheBool $cache FULGUR_CUDA) -eq 'ON'
Assert-CacheBool $cache FULGUR_BUILD_CLI ON
Assert-CacheBool $cache FULGUR_ARCHIVE ON
if (-not ($cache | Where-Object { $_ -match '^FULGUR_LIBARCHIVE_LIBRARY:FILEPATH=.+\.lib$' })) {
    throw 'Use a matching static libarchive for release packages.'
}

if ($isCuda) {
    Assert-CacheBool $cache FULGUR_CUDA_DEVICE_API ON
    Assert-CacheBool $cache FULGUR_BWT ON
    if (-not ($cache -cmatch '^FULGUR_LIBCUBWT_SOURCE_DIR:PATH=.+')) {
        throw 'Build CUDA packages from libcubwt source to include its notices.'
    }
    if (-not ($cache | Where-Object { $_ -match '^FULGUR_CUDA_NOTICE:FILEPATH=.+' })) {
        throw 'Set FULGUR_CUDA_NOTICE to the CUDA Toolkit license.'
    }
}

$outputDir = (New-Item -ItemType Directory -Force -Path $Output).FullName
$config = Join-Path $buildDir 'CPackConfig.cmake'
$packageVersion = [regex]::Match((Get-Content -LiteralPath $config -Raw),
    'set\(CPACK_PACKAGE_VERSION "([^"\r\n]+)"\)').Groups[1].Value
if (!$packageVersion) { throw 'Missing package version in CPack configuration.' }

if ($Sdk -and $CudaBuild) {
    # Consolidated Windows x64 SDK: CPU shared/static library + CUDA static library (fulgur_cuda.lib)
    Assert-CacheBool $cache FULGUR_CUDA OFF
    $cudaDir = (Resolve-Path -LiteralPath $CudaBuild).Path
    $cudaCache = Get-Content -LiteralPath (Join-Path $cudaDir 'CMakeCache.txt')
    if ($cudaCache -notcontains 'CMAKE_BUILD_TYPE:STRING=Release' -or
        ($cudaCache -notcontains 'CMAKE_MSVC_RUNTIME_LIBRARY:UNINITIALIZED=MultiThreaded' -and
         $cudaCache -notcontains 'CMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded')) {
        throw 'CUDA build must be a single-config Release build with static MSVC runtime.'
    }
    Assert-CacheBool $cudaCache FULGUR_CUDA ON
    Assert-CacheBool $cudaCache FULGUR_CUDA_DEVICE_API ON
    Assert-CacheBool $cudaCache FULGUR_BWT ON
    Assert-CacheBool $cudaCache BUILD_SHARED_LIBS OFF
    if (-not ($cudaCache -cmatch '^FULGUR_LIBCUBWT_SOURCE_DIR:PATH=.+')) {
        throw 'CUDA SDK build must use libcubwt source to include its notices.'
    }
    if (-not ($cudaCache | Where-Object { $_ -match '^FULGUR_CUDA_NOTICE:FILEPATH=.+' })) {
        throw 'CUDA SDK build must set FULGUR_CUDA_NOTICE to the CUDA Toolkit license.'
    }
    $cudaConfig = Join-Path $cudaDir 'CPackConfig.cmake'
    $cudaVersion = [regex]::Match((Get-Content -LiteralPath $cudaConfig -Raw),
        'set\(CPACK_PACKAGE_VERSION "([^"\r\n]+)"\)').Groups[1].Value
    if ($cudaVersion -cne $packageVersion) {
        throw "CPU build version ($packageVersion) and CUDA build version ($cudaVersion) must match."
    }

    $name = "Fulgur-$packageVersion-windows-x64-sdk"
    $stage = Join-Path ([System.IO.Path]::GetTempPath()) ("fulgur-win-sdk-" + [guid]::NewGuid().ToString('N'))
    try {
        $root = Join-Path $stage $name
        $cudaStage = Join-Path $stage 'cuda'
        cmake --install $buildDir --config Release --prefix $root --component Development
        if ($LASTEXITCODE -ne 0) { throw 'CPU SDK install failed' }
        if ((Get-CacheBool $cache BUILD_SHARED_LIBS) -eq 'ON') {
            $dll = Join-Path $buildDir 'fulgur.dll'
            if (!(Test-Path -LiteralPath $dll -PathType Leaf)) {
                throw "Expected shared CPU library at $dll"
            }
            New-Item -ItemType Directory -Force -Path (Join-Path $root 'bin') | Out-Null
            Copy-Item -LiteralPath $dll -Destination (Join-Path $root 'bin/fulgur.dll') -Force
        }
        cmake --install $cudaDir --config Release --prefix $cudaStage
        if ($LASTEXITCODE -ne 0) { throw 'CUDA SDK install failed' }

        Copy-Item -LiteralPath (Join-Path $cudaStage 'include/fulgur_cuda.h') -Destination (Join-Path $root 'include/fulgur_cuda.h') -Force
        Copy-Item -LiteralPath (Join-Path $cudaStage 'lib/fulgur.lib') -Destination (Join-Path $root 'lib/fulgur_cuda.lib') -Force
        Copy-Item -LiteralPath (Join-Path $cudaStage 'share/doc/Fulgur/examples/cuda') -Destination (Join-Path $root 'share/doc/Fulgur/examples/cuda') -Recurse -Force
        foreach ($notice in 'NVIDIA-CUDA-LICENSE', 'Apache-2.0.txt', 'libsais-Apache-2.0-LLVM.txt') {
            Copy-Item -LiteralPath (Join-Path $cudaStage "share/doc/Fulgur/$notice") -Destination (Join-Path $root "share/doc/Fulgur/$notice") -Force
        }
        Copy-Item -LiteralPath (Join-Path $cudaStage 'share/doc/Fulgur/libcubwt') -Destination (Join-Path $root 'share/doc/Fulgur/libcubwt') -Recurse -Force

        $cudaTargets = @'
get_filename_component(_IMPORT_PREFIX "${CMAKE_CURRENT_LIST_FILE}" PATH)
get_filename_component(_IMPORT_PREFIX "${_IMPORT_PREFIX}" PATH)
get_filename_component(_IMPORT_PREFIX "${_IMPORT_PREFIX}" PATH)
get_filename_component(_IMPORT_PREFIX "${_IMPORT_PREFIX}" PATH)

add_library(Fulgur::cuda STATIC IMPORTED)
set_target_properties(Fulgur::cuda PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_IMPORT_PREFIX}/include"
  INTERFACE_LINK_LIBRARIES "CUDA::cudart"
  IMPORTED_LOCATION "${_IMPORT_PREFIX}/lib/fulgur_cuda.lib"
)
unset(_IMPORT_PREFIX)
'@
        [System.IO.File]::WriteAllText((Join-Path $root 'lib/cmake/Fulgur/FulgurCudaTargets.cmake'), $cudaTargets + "`n", [System.Text.UTF8Encoding]::new($false))

        $zipPath = Join-Path $outputDir "$name.zip"
        if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }
        Compress-Archive -Path $root -DestinationPath $zipPath -CompressionLevel Optimal
        Update-Sha256Sums $outputDir "$name.zip"
        & "$PSScriptRoot/check-windows-package.ps1" -Package $zipPath
    } finally {
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    }
    return
}

if ($Sdk) {
    $name = if ($isCuda) { "Fulgur-$packageVersion-windows-x64-cuda-sdk" } else { "Fulgur-$packageVersion-windows-x64-cpu-sdk" }
} elseif ($isCuda) {
    $name = "Fulgur-$packageVersion-windows-x64"
} else {
    $name = "Fulgur-$packageVersion-windows-x64-cpu"
}
$packageOptions = @()
if (!$Sdk) { $packageOptions += @('-D', "CPACK_INSTALL_CMAKE_PROJECTS=$buildDir;Fulgur;Runtime;/") }
cpack --config $config -C Release -G ZIP -B $outputDir -D "CPACK_PACKAGE_FILE_NAME=$name" @packageOptions
if ($LASTEXITCODE -ne 0) { throw "CPack ZIP failed with exit code $LASTEXITCODE" }
Update-Sha256Sums $outputDir "$name.zip"
& "$PSScriptRoot/check-windows-package.ps1" -Package (Join-Path $outputDir "$name.zip")
