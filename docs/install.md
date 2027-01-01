# Install Fulgur

Each mainstream platform ships one universal binary covering both NVIDIA GPUs
and plain CPUs. CPU execution needs no NVIDIA software; GPU acceleration needs
a compatible NVIDIA driver (the prebuilt CLI bundles the CUDA runtime). Every
release artifact verifies against a single aggregate `SHA256SUMS` manifest.

## Linux x86-64

### Universal installer

```sh
curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
```

Selects the universal GPU + CPU tarball on glibc 2.34+ systems and falls back
automatically to `fulgur-linux-x86_64-static` (musl static CPU) on Alpine or
older glibc. Installs to `~/.local/bin/fulgur` (or `/usr/local/bin/fulgur` as
root). Add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile if
needed.

Customize or remove an installation:

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/install.sh
sh install.sh --dry-run                       # preview asset, URL, and target
sh install.sh --static                        # force the static CPU binary
sh install.sh --prefix /usr/local             # install into /usr/local/bin/fulgur
sh install.sh --uninstall --prefix /usr/local # remove from /usr/local/bin/fulgur
```

### Signed APT and DNF repositories

**Debian / Ubuntu** (`libc6 >= 2.34`, universal GPU + CPU):

```sh
sudo install -dm755 /etc/apt/keyrings
curl -fsSL https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/fulgur.asc | sudo gpg --dearmor -o /etc/apt/keyrings/fulgur.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/fulgur.gpg] https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/apt stable main" | sudo tee /etc/apt/sources.list.d/fulgur.list
sudo apt update && sudo apt install fulgur
```

**Fedora / RHEL 9+** (`glibc >= 2.34`, universal GPU + CPU):

```sh
sudo tee /etc/yum.repos.d/fulgur.repo <<'EOF'
[fulgur]
name=Fulgur
baseurl=https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/rpm/$basearch
enabled=1
gpgcheck=1
repo_gpgcheck=1
gpgkey=https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/fulgur.asc
EOF
sudo dnf install fulgur
```

### Direct release packages and SDK

Download from the [v0.1.0 release](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0)
alongside `SHA256SUMS`:

| System | Asset |
| --- | --- |
| Debian / Ubuntu (`libc6 >= 2.34`) | `fulgur_0.1.0-1_amd64.deb` |
| Fedora / RHEL 9+ / Rocky (`glibc >= 2.34`) | `fulgur-0.1.0-1.x86_64.rpm` |
| Any glibc 2.34+ Linux x86-64 | `Fulgur-0.1.0-linux-x86_64.tar.gz` (CLI, man page, completions, docs, notices) |
| Alpine/musl, older glibc, scratch containers | `fulgur-linux-x86_64-static` (static musl CPU binary) |
| C / CUDA SDK | `Fulgur-0.1.0-linux-x86_64-sdk.tar.gz` (`libfulgur.a`, `libfulgur_cuda.a`, headers, CMake, `pkg-config`, examples) |

Verify and install a `.deb` locally (replace `apt` with `dnf` for `.rpm`):

```sh
file=fulgur_0.1.0-1_amd64.deb
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS && sudo apt install "./$file"
```

Remove with `sudo apt remove fulgur` or `sudo dnf remove fulgur`.

### Arch Linux

Build and install the pinned universal package directly from this repository's
`PKGBUILD`:

```sh
cd release/arch/fulgur-bin
makepkg -si
```

See [`release/arch/README.md`](../release/arch/README.md) for packaging
details.

## Windows x64

Prebuilt Windows x64 binaries link the MSVC runtime statically (`/MT`) and need
no Visual C++ redistributable or CUDA Toolkit.

### Scoop (live)

```powershell
scoop bucket add fulgur https://github.com/aesxsc/scoop-bucket
scoop install fulgur
```

### Direct ZIP and SDK

| Package | Contents |
| --- | --- |
| `Fulgur-0.1.0-windows-x64.zip` | Universal CLI (GPU + automatic CPU fallback, Extreme BWT) |
| `Fulgur-0.1.0-windows-x64-sdk.zip` | Consolidated SDK (`fulgur.dll`/`fulgur.lib` CPU + `fulgur_cuda.lib` CUDA, headers, CMake config, examples) |

Verify against `SHA256SUMS`, extract, and add `bin` to `PATH` (keep the bundled
`cudart64_*.dll` next to `fulgur.exe`):

```powershell
$zip = 'Fulgur-0.1.0-windows-x64.zip'
$expected = (Select-String -Path SHA256SUMS -Pattern "  $([regex]::Escape($zip))$").Line.Split(' ', 2)[0]
if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'SHA-256 mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath "$env:LOCALAPPDATA\Fulgur" -Force
$bin = "$env:LOCALAPPDATA\Fulgur\Fulgur-0.1.0-windows-x64\bin"
$env:Path = "$bin;$env:Path"
fulgur --version
```

Before replacing or removing an extracted folder right after a GPU run, run
`fulgur gpu stop` so the idle session releases its executable lock (sessions
also exit automatically after 60 s idle).

**WinGet:** Upstream submission for `Fulgur.Fulgur` is open at
[microsoft/winget-pkgs#522335](https://github.com/microsoft/winget-pkgs/pull/522335).

## macOS, Nix, ARM64, and Python

- **Homebrew (macOS and Linux CPU source build):**
  ```sh
  brew install aesxsc/tap/fulgur
  ```
  Builds the portable CPU binary from the verified `v0.1.0` source tarball
  ([`release/homebrew/fulgur.rb`](../release/homebrew/fulgur.rb)).
- **Nix (Linux and macOS CPU source build):**
  ```sh
  nix profile install github:aesxsc/fulgur
  ```
  Or run without installing (`nix run github:aesxsc/fulgur -- --version`), or
  build without flakes from [`release/nix/package.nix`](../release/nix/package.nix):
  ```sh
  nix-build -E 'with import <nixpkgs> {}; callPackage ./release/nix/package.nix {}'
  ```
- **Python (`fulgur-compress`):**
  ```sh
  python -m pip install fulgur-compress
  ```
  PyPI distributes portable Linux x86-64 CPU wheels for Python 3.10 through
  3.13 (imported as `import fulgur`). For CUDA acceleration, CUDA device
  arrays, or Windows and macOS installs, build from source following
  [`bindings/python/README.md`](../bindings/python/README.md).
- **ARM64 Linux and macOS source builds:** Build natively with CMake and Ninja
  ([`docs/build.md`](build.md)). Worker stack frames stay under 32 KiB for
  musl's 128 KiB thread stacks, and ARM64 enables NEON SIMD automatically.

[Distribution overview](../release/distribution.md) · [Build from source](build.md)

## Platform and hardware requirements

| Target | Requirements |
| --- | --- |
| Linux x86-64 (prebuilt) | glibc 2.34+ (`libc`, `libm`, dynamic loader). NVIDIA GPU acceleration requires compute capability 7.5+ (Turing through Blackwell: SM 75, 80, 89, 90, 100, 120 + SM 75 PTX) and a CUDA 13.x-compatible NVIDIA driver (branch 580+) |
| Windows x64 (prebuilt) | Windows 11 x64 (`KERNEL32.dll`, `bcrypt.dll`, `ADVAPI32.dll`, plus bundled `cudart64_13.dll`; no MSVC runtime or CUDA Toolkit install required). NVIDIA GPU acceleration requires SM 75+ and driver branch 580+ |
| C / CUDA SDK | CMake 3.22+ (3.26+ for CUDA examples), plus `pkg-config` on Linux. CPU consumers (`Fulgur::fulgur` / `fulgur.pc`) need no CUDA Toolkit; CUDA consumers (`COMPONENTS CUDA` / `fulgur-cuda.pc`) require a matching CUDA Toolkit at link time |
| Source builds | CMake 3.26+, C++17 compiler (C++20 for `rescue/` and tests), `libarchive` 3.8+ (optional with `-DFULGUR_ARCHIVE=OFF`) |

Tracked device allocations on host-buffer workloads (excluding CUDA context
overhead): **96 MiB** (`lz`), **437 MiB** (`fast`), **496 MiB** (`high`).
`extreme` adapts its maximum block size to free VRAM from 64 MiB to 1,024 MiB
([`docs/usage.md`](usage.md#compression-choices)).

## Troubleshooting

- **Wrong binary on `PATH`:** Check `command -v fulgur` and `fulgur --version`.
  `~/.local/bin/fulgur` shadows `/usr/bin/fulgur` if listed earlier.
- **Alpine/musl or older glibc:** `install.sh` selects
  `fulgur-linux-x86_64-static` automatically, or pass `--static`.
- **GPU not used automatically:** Run `fulgur -V -v` and `nvidia-smi`, or pass
  `-v` to inspect the backend selection. Confirm an SM 75+ GPU and NVIDIA
  driver branch 580+. On small files or when CPU is faster, `auto` stays on
  CPU; pass `--backend cuda` to require GPU execution.
