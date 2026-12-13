"""Write the Linux Homebrew tap formula without contacting a remote."""
import argparse
import hashlib
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="directory of verified release archives")
    parser.add_argument("tap", type=Path, help="destination tap checkout")
    parser.add_argument("--github", help="approved public OWNER/REPOSITORY instead of local assets")
    args = parser.parse_args()
    template = Path(__file__).parent / "Formula" / "fulgur.rb.in"
    formula = template.read_text(encoding="utf-8")
    version = re.search(r'^  version "([^"]+)"', formula, re.M)[1]
    expected = re.search(r'^  sha256 "([0-9a-f]{64})"', formula, re.M)[1]
    archive = args.assets / f"Fulgur-{version}-linux-x86_64-cpu-sdk.tar.gz"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            parser.error(f"SDK checksum mismatch for {archive}")

    homepage = args.assets.resolve().as_uri()
    base = homepage
    if args.github:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.github):
            parser.error("expected OWNER/REPOSITORY")
        homepage = f"https://github.com/{args.github}"
        base = f"{homepage}/releases/download/v{version}"

    target = args.tap / "Formula" / "fulgur.rb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(formula.replace("@HOMEPAGE@", homepage).replace("@RELEASE_BASE@", base),
                      encoding="utf-8")


if __name__ == "__main__":
    main()
