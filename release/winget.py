"""Generate local WinGet manifests for the x64 software installer."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


SCHEMA = "1.10.0"
LOCALE = "en-US"
INSTALLER = re.compile(r"Fulgur-(\d+\.\d+\.\d+(?:-(?:alpha|beta|rc)\.\d+)?)-windows-x64-cpu\.exe")


def quote(value):
    return json.dumps(value, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installer", type=Path, help="final signed NSIS software installer")
    parser.add_argument("url", help="immutable HTTPS URL of the same installer bytes")
    parser.add_argument("output", type=Path, help="directory in which to create the manifest tree")
    parser.add_argument("--package-id", default="Fulgur.Fulgur")
    args = parser.parse_args()

    match = INSTALLER.fullmatch(args.installer.name)
    if not match or not args.installer.is_file():
        parser.error("use the Fulgur-<version>-windows-x64-cpu.exe installer")
    version = match[1]
    package_id = args.package_id
    if len(package_id) > 128 or not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", package_id):
        parser.error("package ID must contain dot-separated publisher and package names")
    url = urlsplit(args.url)
    if (url.scheme != "https" or not url.hostname or url.username is not None or
            url.query or url.fragment or unquote(url.path.rsplit("/", 1)[-1]) != args.installer.name):
        parser.error("use the immutable HTTPS release URL ending in the installer filename")
    with args.installer.open("rb") as installer:
        if installer.read(2) != b"MZ":
            parser.error("installer must be a Windows executable")
        installer.seek(0)
        digest = hashlib.file_digest(installer, "sha256").hexdigest().upper()

    target = args.output.joinpath("manifests", package_id[0].lower(), *package_id.split("."), version)
    target.mkdir(parents=True, exist_ok=True)
    base = f"PackageIdentifier: {quote(package_id)}\nPackageVersion: {quote(version)}\n"
    manifests = (
        ("version", "", f"DefaultLocale: {LOCALE}\n"),
        ("defaultLocale", f".locale.{LOCALE}", f"""PackageLocale: {LOCALE}
Publisher: Fulgur contributors
PackageName: Fulgur
License: BSD-3-Clause
ShortDescription: File and directory compression with a portable software codec.
"""),
        ("installer", ".installer", f"""InstallerType: nullsoft
Scope: machine
Commands:
  - fulgur
Installers:
  - Architecture: x64
    InstallerUrl: {quote(args.url)}
    InstallerSha256: {digest}
"""),
    )
    for kind, suffix, body in manifests:
        schema = f"https://aka.ms/winget-manifest.{kind}.{SCHEMA}.schema.json"
        (target / f"{package_id}{suffix}.yaml").write_text(
            f"# yaml-language-server: $schema={schema}\n\n{base}{body}"
            f"ManifestType: {kind}\nManifestVersion: {SCHEMA}\n", encoding="utf-8", newline="\n"
        )
    print(target)


if __name__ == "__main__":
    main()
