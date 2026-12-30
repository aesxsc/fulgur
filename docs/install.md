# Install Fulgur

One universal download per mainstream platform covers both NVIDIA GPUs and
plain CPUs. CPU operation requires no NVIDIA software; GPU acceleration
requires a compatible NVIDIA driver (the prebuilt CLI bundles the CUDA
runtime). Every release artifact verifies against a single aggregate
`SHA256SUMS` manifest.

## Linux x86-64

```sh
curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
```

Installs the universal GPU+CPU binary on glibc 2.34+ systems and falls back
automatically to `fulgur-linux-x86_64-static` (zero-dependency musl static CPU)
on Alpine/musl or older glibc. Installs to `~/.local/bin/fulgur` (or
`/usr/local/bin/fulgur` as root). Add `export PATH="$HOME/.local/bin:$PATH"`
to your shell profile if needed.

To inspect or customize the install:

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/install.sh
sh install.sh --dry-run            # preview archive, URL, and destination
sh install.sh --static             # force the static CPU fallback binary
sh install.sh --prefix /usr/local            # install into /usr/local/bin/fulgur
sh install.sh --uninstall --prefix /usr/local # remove from /usr/local/bin/fulgur
```

### Native packages, tarball, and static fallback

Download from the [v0.1.0 release](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0)
alongside `SHA256SUMS`:

| System | Package / Asset |
| --- | --- |
| Debian / Ubuntu (`libc6 >= 2.34`) | `fulgur_0.1.0-1_amd64.deb` |
| Fedora / RHEL 9+ / Rocky (`glibc >= 2.34`) | `fulgur-0.1.0-1.x86_64.rpm` |
| Arch Linux (AUR packaging) | `fulgur-bin` ([`release/arch/`](../release/arch/README.md)) |
| Any glibc 2.34+ Linux x86-64 | `Fulgur-0.1.0-linux-x86_64.tar.gz` (CLI, man page, completions, docs, notices) |
| Alpine/musl, older glibc, scratch containers, CUDA-free | `fulgur-linux-x86_64-static` (zero-dependency musl-static CPU fallback) |
| C / CUDA SDK | `Fulgur-0.1.0-linux-x86_64-sdk.tar.gz` (`libfulgur.a` CPU + `libfulgur_cuda.a` CUDA, headers, CMake, `pkg-config`, examples) |

Verify and install a `.deb` (replace `apt` with `dnf` for `.rpm`):

```sh
file=fulgur_0.1.0-1_amd64.deb
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS && sudo apt install "./$file"
```

Uninstall with `sudo apt remove fulgur` or `sudo dnf remove fulgur`.

### Signed APT / DNF repositories and Arch AUR

- **Debian / Ubuntu (signed APT repo):**
  ```sh
  curl -fsSL https://aesxsc.github.io/fulgur-repo/fulgur.asc | sudo gpg --dearmor -o /etc/apt/keyrings/fulgur.gpg
  echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/fulgur.gpg] https://aesxsc.github.io/fulgur-repo/apt stable main" | sudo tee /etc/apt/sources.list.d/fulgur.list
  sudo apt update && sudo apt install fulgur
  ```
- **Fedora / RHEL 9+ (signed DNF repo):**
  ```sh
  sudo tee /etc/yum.repos.d/fulgur.repo <<'EOF'
  [fulgur]
  name=Fulgur
  baseurl=https://aesxsc.github.io/fulgur-repo/rpm/$basearch
  enabled=1
  gpgcheck=1
  repo_gpgcheck=1
  gpgkey=https://aesxsc.github.io/fulgur-repo/fulgur.asc
  EOF
  sudo dnf install fulgur
  ```
- **Arch Linux (AUR):** `yay -S fulgur-bin` (or `paru -S fulgur-bin`; see [`release/arch/README.md`](../release/arch/README.md)).

## Windows x64

Native Windows x64 binaries link the MSVC runtime statically (`/MT`) and need
no Visual C++ redistributable or CUDA Toolkit.

| Package | Contents |
| --- | --- |
| `Fulgur-0.1.0-windows-x64.zip` | Universal CLI (GPU + automatic CPU fallback, Extreme BWT; WinGet and Scoop manifest generators are in [`release/windows-channels.md`](../release/windows-channels.md)) |
| `Fulgur-0.1.0-windows-x64-sdk.zip` | Consolidated SDK (`fulgur.dll`/`fulgur.lib` CPU + `fulgur_cuda.lib` CUDA, headers, CMake config, examples) |

Verify in PowerShell against `SHA256SUMS`, extract, add `bin` to `PATH` (for
the current session; persist via `[Environment]::SetEnvironmentVariable`), and
check the install (keep any bundled `cudart64_*.dll` alongside `fulgur.exe`):

```powershell
$zip = 'Fulgur-0.1.0-windows-x64.zip'
$expected = (Select-String -Path SHA256SUMS -Pattern "  $([regex]::Escape($zip))$").Line.Split(' ', 2)[0]
if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'SHA-256 mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath "$env:LOCALAPPDATA\Fulgur" -Force
$bin = "$env:LOCALAPPDATA\Fulgur\Fulgur-0.1.0-windows-x64\bin"
$env:Path = "$bin;$env:Path"
fulgur --version
```

Before replacing or deleting a Windows folder right after a GPU run, run
`fulgur gpu stop` so the idle session releases its executable lock (sessions
also exit automatically after 60 s idle).

**Package managers (Windows):**
- **WinGet:** `winget install Fulgur.Fulgur`
- **Scoop:** `scoop bucket add fulgur https://github.com/aesxsc/scoop-bucket && scoop install fulgur`

## Other platforms and bindings

- **Alpine / musl & older glibc** — `install.sh` automatically selects
  `fulgur-linux-x86_64-static` (or download it directly from Releases).
- **Homebrew (macOS & Linux source build)** — `brew install aesxsc/tap/fulgur`
  (formula in [`release/homebrew/fulgur.rb`](../release/homebrew/fulgur.rb)).
- **Nix / Nixpkgs** — Derivation in [`release/nix/package.nix`](../release/nix/package.nix)
  (CPU build for Linux x86-64, ARM64, and macOS).
- **Python (PyPI & CUDA source builds)** — `python -m pip install fulgur-compress`
  (portable `manylinux` CPU wheels; imports as `import fulgur`). For CUDA
  device arrays and GPU acceleration, build from source with
  `python -m pip install -Ccmake.define.FULGUR_CUDA=ON ./bindings/python`
  (see [`bindings/python/README.md`](../bindings/python/README.md)).
- **ARM64 Linux & macOS** — Build cleanly from source with CMake + Ninja
  ([`docs/build.md`](build.md)). Worker stack frames stay under 32 KiB for
  musl's 128 KiB thread stacks, and ARM64 builds enable native NEON SIMD
  automatically.

[Distribution overview](../release/distribution.md) · [Build from source](build.md)

## Platform and hardware requirements

| Target | Requirements |
| --- | --- |
| Linux x86-64 (prebuilt) | glibc 2.34+ (`libc`, `libm`, dynamic loader). Accelerates automatically on NVIDIA GPUs with compute capability **7.5+** (Turing through Blackwell: native cubins for SM 75, 80, 89, 90, 100, 120 + SM 75 PTX) and a CUDA 13.x-compatible NVIDIA driver (branch 580+) |
| Windows x64 (prebuilt) | Windows 11 x64 (`KERNEL32.dll`, `bcrypt.dll`, `ADVAPI32.dll`, plus the bundled `cudart64_13.dll` on CUDA 13.3+ shared-runtime builds; no MSVC runtime or CUDA Toolkit install required). Accelerates automatically on NVIDIA GPUs (SM 75+, CUDA 13.x-compatible driver branch 580+) |
| C / CUDA SDK | CMake 3.22+ or `pkg-config`. CPU consumers (`Fulgur::fulgur` / `fulgur.pc`) need no CUDA Toolkit; CUDA consumers (`COMPONENTS CUDA` / `fulgur-cuda.pc`) require a matching CUDA Toolkit at link time |
| Source builds | CMake 3.26+, C++17 compiler (C++20 for `rescue/` and the default test suite), `libarchive` 3.8+ (optional with `-DFULGUR_ARCHIVE=OFF`) |

Tracked device allocations on host-buffer workloads (excluding CUDA context
overhead): **96 MiB** (`lz`), **437 MiB** (`fast`), **496 MiB** (`high`).
`extreme` adapts its maximum block size to free VRAM (64–1,024 MiB; see
[`docs/usage.md`](usage.md#compression-choices)).

## Troubleshooting

- **Wrong binary on `PATH`** — Check `command -v fulgur` and `fulgur --version`.
  `~/.local/bin/fulgur` shadows `/usr/bin/fulgur` if listed earlier.
- **Alpine/musl or older glibc** — Use `fulgur-linux-x86_64-static`
  (`install.sh` selects it automatically, or pass `--static`), or build natively
  from source with [`docs/build.md`](build.md).
- **GPU not used automatically** — Run `fulgur -V -v` and `nvidia-smi`, or pass
  `-v` to inspect the automatic backend decision. Confirm a compute capability
  7.5+ GPU and CUDA 13.x-compatible driver (branch 580+). On machines where the
  CPU outperforms an entry-level GPU, `auto` stays on CPU; pass `--backend cuda`
  to force GPU execution.
