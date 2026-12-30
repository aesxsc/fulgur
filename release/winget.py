"""Generate local WinGet 1.10.0 manifests for the universal Windows x64 portable ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import zipfile


SCHEMA = "1.10.0"
LOCALE = "en-US"
ARCHIVE = re.compile(r"Fulgur-(\d+\.\d+\.\d+(?:-(?:alpha|beta|rc)\.\d+)?)-windows-x64\.zip")


def quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _lookup_sha256sums(sums_path: Path, name: str) -> str:
    matches = []
    for line in sums_path.read_text(encoding="ascii").splitlines():
        if len(line) > 66 and line[64:66] == "  " and line[66:] == name:
            digest = line[:64]
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                matches.append(digest)
    if len(matches) != 1:
        raise ValueError(f"expected one valid SHA256SUMS entry for {name}")
    return matches[0]


def generate(archive: Path, url_str: str, output: Path, package_id: str = "Fulgur.Fulgur") -> Path:
    match = ARCHIVE.fullmatch(archive.name)
    if not match or not archive.is_file():
        raise ValueError("use the Fulgur-<version>-windows-x64.zip archive")
    version = match[1]
    if len(package_id) > 128 or not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", package_id):
        raise ValueError("package ID must contain dot-separated publisher and package names")
    url = urlsplit(url_str)
    if (url.scheme != "https" or not url.hostname or url.username is not None or
            url.query or url.fragment or unquote(url.path.rsplit("/", 1)[-1]) != archive.name):
        raise ValueError("use the immutable HTTPS release URL ending in the ZIP filename")

    with archive.open("rb") as fh:
        digest_lower = hashlib.file_digest(fh, "sha256").hexdigest()
        sums_path = archive.parent / "SHA256SUMS"
        if sums_path.is_file():
            expected = _lookup_sha256sums(sums_path, archive.name)
            if expected != digest_lower:
                raise ValueError("archive does not match adjacent SHA256SUMS")
        fh.seek(0)
        with zipfile.ZipFile(fh) as zf:
            exe_member = f"{archive.stem}/bin/fulgur.exe"
            if zf.namelist().count(exe_member) != 1:
                raise ValueError(f"expected one {exe_member} entry inside the ZIP")
            with zf.open(exe_member) as exe:
                if exe.read(2) != b"MZ":
                    raise ValueError("nested fulgur.exe must be a Windows executable")

    digest = digest_lower.upper()
    rel_path = f"{archive.stem}\\bin\\fulgur.exe"
    target = output.joinpath("manifests", package_id[0].lower(), *package_id.split("."), version)
    target.mkdir(parents=True, exist_ok=True)
    base = f"PackageIdentifier: {quote(package_id)}\nPackageVersion: {quote(version)}\n"
    manifests = (
        ("version", "", f"DefaultLocale: {LOCALE}\n"),
        ("defaultLocale", f".locale.{LOCALE}", f"""PackageLocale: {LOCALE}
Publisher: Fulgur contributors
PackageName: Fulgur
License: BSD-3-Clause
ShortDescription: GPU-accelerated lossless file, directory, and stream compression.
"""),
        ("installer", ".installer", f"""InstallerType: zip
NestedInstallerType: portable
Installers:
  - Architecture: x64
    InstallerUrl: {quote(url_str)}
    InstallerSha256: {digest}
    NestedInstallerFiles:
      - RelativeFilePath: {quote(rel_path)}
        PortableCommandAlias: fulgur
"""),
    )
    for kind, suffix, body in manifests:
        schema = f"https://aka.ms/winget-manifest.{kind}.{SCHEMA}.schema.json"
        (target / f"{package_id}{suffix}.yaml").write_text(
            f"# yaml-language-server: $schema={schema}\n\n{base}{body}"
            f"ManifestType: {kind}\nManifestVersion: {SCHEMA}\n",
            encoding="utf-8",
            newline="\n",
        )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="verified universal Fulgur-<version>-windows-x64.zip")
    parser.add_argument("url", help="immutable HTTPS release URL of the exact ZIP archive")
    parser.add_argument("output", type=Path, help="directory in which to create the manifest tree")
    parser.add_argument("--package-id", default="Fulgur.Fulgur")
    args = parser.parse_args()
    try:
        target = generate(args.archive, args.url, args.output, args.package_id)
    except (OSError, ValueError, zipfile.BadZipFile) as err:
        parser.error(str(err))
    print(target)


if __name__ == "__main__":
    main()
