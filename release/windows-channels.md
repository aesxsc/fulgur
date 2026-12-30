# Windows distribution

Windows x64 releases ship two ZIP archives validated natively on Windows 11
with Visual Studio 2022 and CUDA 13.5:

- `Fulgur-<version>-windows-x64.zip` — universal CLI (accelerates on NVIDIA GPUs
  when present; runs on CPU otherwise; used directly by direct downloads,
  WinGet portable, and Scoop)
- `Fulgur-<version>-windows-x64-sdk.zip` — consolidated CPU + CUDA SDK
  (`fulgur.dll`/`fulgur.lib` + static CUDA `fulgur_cuda.lib`, headers, CMake
  config, examples, and notices)

Both archives are recorded in the single aggregate `SHA256SUMS` manifest
alongside the Linux release assets via [`release/merge_release.py`](merge_release.py).

## Prepare WinGet and Scoop manifests

Build the [x64 packages](../docs/build.md#windows-packages) on Windows, keep
`Fulgur-<version>-windows-x64.zip` next to `SHA256SUMS`, and generate both
manifests with Python 3.11+ (neither generator uploads files):

```powershell
$version = '0.1.0'
$repo = 'OWNER/REPO'
$zip = "out/packages/Fulgur-$version-windows-x64.zip"
$url = "https://github.com/$repo/releases/download/v$version/Fulgur-$version-windows-x64.zip"
./release/check-windows-package.ps1 -Package $zip
python release/scoop.py $zip $repo out/scoop
python release/winget.py $zip $url out/winget
winget validate --manifest "out/winget/manifests/f/Fulgur/Fulgur/$version"
```

- **Scoop** (`release/scoop.py`) exposes `bin\fulgur.exe` as a per-user shim.
- **WinGet** (`release/winget.py`) emits WinGet 1.10.0 `InstallerType: zip` /
  `NestedInstallerType: portable` manifests registering `fulgur` from
  `Fulgur-<version>-windows-x64\bin\fulgur.exe` (pass `--package-id` to override
  the default `Fulgur.Fulgur`).

## Native checks

1. Verify both ZIP archives with `./release/check-windows-package.ps1`, test
   consuming the consolidated SDK ZIP from a path with spaces, and verify
   cross-OS round trips against Linux archives.
2. On a clean Windows machine, rehearse both
   `scoop install .\out\scoop\bucket\fulgur.json` and
   `winget install --manifest out/winget/manifests/f/Fulgur/Fulgur/$version`
   against the exact release bytes, verify `Get-Command fulgur`,
   `fulgur --version`, and a directory round trip, then confirm both uninstall
   cleanly.
3. Publish the combined GitHub release first, verify the public asset hashes
   against the single aggregate `SHA256SUMS`, and submit the WinGet and Scoop
   manifests only after publication.
