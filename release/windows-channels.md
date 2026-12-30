# Windows distribution

Windows x64 releases ship two ZIP archives built natively on Windows 11 with
Visual Studio 2022 and CUDA 13.5:

- `Fulgur-<version>-windows-x64.zip`: universal CLI (uses NVIDIA GPUs when
  present, falls back to CPU otherwise; shared by direct downloads, Scoop, and
  WinGet).
- `Fulgur-<version>-windows-x64-sdk.zip`: consolidated CPU + CUDA SDK
  (`fulgur.dll`/`fulgur.lib` and static `fulgur_cuda.lib`, headers, CMake
  config, examples, and notices).

Both archives are recorded in the aggregate `SHA256SUMS` manifest alongside
Linux release assets via [`release/merge_release.py`](merge_release.py).

## Prepare Scoop and WinGet manifests

Build the [x64 packages](../docs/build.md#windows-packages) on Windows, keep
`Fulgur-<version>-windows-x64.zip` next to `SHA256SUMS`, and generate both
manifests with Python 3.11+ (neither generator uploads files):

```powershell
$version = '0.1.0'
$repo = 'aesxsc/fulgur'
$zip = "out/packages/Fulgur-$version-windows-x64.zip"
$url = "https://github.com/$repo/releases/download/v$version/Fulgur-$version-windows-x64.zip"
./release/check-windows-package.ps1 -Package $zip
python release/scoop.py $zip $repo out/scoop
python release/winget.py $zip $url out/winget
winget validate --manifest "out/winget/manifests/f/Fulgur/Fulgur/$version"
```

- **Scoop** (`release/scoop.py`) exposes `bin\fulgur.exe` as a per-user shim
  (published via [`aesxsc/scoop-bucket`](https://github.com/aesxsc/scoop-bucket)).
- **WinGet** (`release/winget.py`) emits WinGet 1.10.0 `InstallerType: zip` /
  `NestedInstallerType: portable` manifests registering `fulgur` from
  `Fulgur-<version>-windows-x64\bin\fulgur.exe` (pass `--package-id` to override
  `Fulgur.Fulgur`).

## Native checks

1. Verify both ZIP archives with `./release/check-windows-package.ps1`, consume
   the consolidated SDK ZIP from a path containing spaces, and run cross-OS
   round trips against Linux archives.
2. On a clean Windows machine, test both
   `scoop install .\out\scoop\bucket\fulgur.json` and
   `winget install --manifest out/winget/manifests/f/Fulgur/Fulgur/$version`
   against the exact release bytes, verify `Get-Command fulgur`,
   `fulgur --version`, and a directory round trip, then confirm clean removal.
3. Publish the combined GitHub release first, verify the public asset hashes
   against `SHA256SUMS`, and submit Scoop and WinGet updates afterward.
