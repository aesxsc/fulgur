# Windows distribution

Windows x64 packages are validated natively on Windows 11 with Visual Studio
2022 and CUDA 13.3. The commands below prepare local manifests with Python 3.11
or later. Neither generator uploads files.

Build the [x64 packages](../docs/build.md#windows-packages) on Windows.
Use the CPU runtime for both package managers. The CUDA ZIP and installer
are separate downloads for NVIDIA systems (and also fall back cleanly to CPU
when no NVIDIA GPU is present). Both installers own the same directory and
command, so test them on separate clean systems. The shared CPU SDK and static
CUDA SDK are separate ZIP archives.

## Prepare the manifests

Use the approved public repository name as `$repo` in `owner/repository`
form. Keep the CPack ZIP, including its top-level directory, next to
its SHA-256 file. Sign the final NSIS installer and regenerate its
checksum after signing. Confirm the expected signer before proceeding.

```powershell
$version = '0.1.0'
$name = "Fulgur-$version-windows-x64-cpu"
$base = "https://github.com/$repo/releases/download/v$version"
$zip = "out/packages/$name.zip"
$exe = "out/packages/$name.exe"
./release/check-windows-package.ps1 -Package $zip
./release/check-windows-package.ps1 -Package $exe
Get-AuthenticodeSignature $exe
```

```powershell
python release/scoop.py $zip $repo out/scoop
python release/winget.py $exe "$base/$name.exe" out/winget
winget validate --manifest "out/winget/manifests/f/Fulgur/Fulgur/$version"
```

The [Scoop manifest](https://github.com/ScoopInstaller/Scoop/wiki/App-Manifests)
uses the ZIP’s `bin\fulgur.exe` as a per-user shim. The
[WinGet manifests](https://learn.microsoft.com/windows/package-manager/package/manifest)
describe a machine-wide NSIS installation. Confirm the WinGet identifier
before submission. Override it with `--package-id` if required and use
the printed directory for validation.

## Native checks

1. Test the ZIP and installer directly, including upgrade, PATH handling,
   removal, and restoring CPU and CUDA archives from Linux. Run
   [the installer tests](test-windows-installer.ps1) on a disposable system.
2. For a private rehearsal, point **copies** of the manifests at an approved
   HTTPS staging location serving the exact release bytes. On separate
   Windows machines run `scoop install .\out\scoop\bucket\fulgur.json` and
   `winget install --manifest DIRECTORY` with local manifests enabled.
   Verify `Get-Command fulgur`, `fulgur --version` and a directory round trip.
   Test upgrades from the previous version when available. After
   `scoop uninstall fulgur` or `winget uninstall --id Fulgur.Fulgur --exact`,
   check a new shell for leftover shims and PATH entries.
3. Keep release publication and package submissions separate. After approved
   release publication, verify both public asset hashes and repeat the
   package-manager checks with the original manifests. Submit the WinGet
   manifest tree or add the Scoop entry to a bucket only with approval.
