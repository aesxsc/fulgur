"""Acquire real-world Fulgur tiers and verify or freeze their byte manifests."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import zlib
from urllib.request import Request, urlopen

from exclusive import entrypoint

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("real-dev", "real-extended", "real-specialized", "real-holdout", "real-holdout-media",
         "real-sustained")


def download(row, destination):
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(row["url"], headers={"User-Agent": "Fulgur benchmark corpus acquisition"})
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            if response.status != 200:
                raise ValueError(f"Download did not return a complete object: {row['name']}")
            if row.get("member"):
                with tarfile.open(fileobj=response, mode="r|gz") as container:
                    for member in container:
                        if Path(member.name).name == row["member"] and member.isfile():
                            with container.extractfile(member) as contents:
                                shutil.copyfileobj(contents, output, 1 << 20)
                            break
                    else:
                        raise ValueError(f"Missing requested archive member: {row['member']}")
            elif row.get("transform") == "first-gzip-member":
                digest = hashlib.sha256()
                gzip_member = zlib.decompressobj(16 + zlib.MAX_WBITS)
                for block in iter(lambda: response.read(1 << 20), b""):
                    digest.update(block)
                    while block and not gzip_member.eof:
                        output.write(gzip_member.decompress(block, 1 << 20))
                        block = gzip_member.unconsumed_tail
                if not gzip_member.eof or digest.hexdigest() != row["source_sha256"]:
                    raise ValueError(f"Invalid or changed gzip image: {row['name']}")
            elif row.get("transform") == "gunzip":
                with gzip.GzipFile(fileobj=response) as expanded:
                    shutil.copyfileobj(expanded, output, 1 << 20)
            else:
                shutil.copyfileobj(response, output, 1 << 20)
                expected = row.get("expected_bytes")
                if expected is not None and output.tell() < expected:
                    resume_headers = dict(request.headers, Range=f"bytes={output.tell()}-")
                    if response.headers.get("ETag"):
                        resume_headers["If-Range"] = response.headers["ETag"]
                    followup = Request(row["url"], headers=resume_headers)
                    with urlopen(followup, timeout=60) as remaining:
                        if (remaining.status != 206 or remaining.headers.get("Content-Range") !=
                                f"bytes {output.tell()}-{expected - 1}/{expected}"):
                            raise ValueError(f"Server could not resume the incomplete object: {row['name']}")
                        shutil.copyfileobj(remaining, output, 1 << 20)
                if expected is not None and output.tell() != expected:
                    raise ValueError(f"Incomplete or oversized response: {row['name']}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def acquire(tier, allow_freeze, data_root):
    rows = json.loads((ROOT / "bench/real-sources.json").read_text(encoding="utf-8"))[tier]
    frozen = ROOT / "bench" / f"{tier}-manifest.json"
    expected = json.loads(frozen.read_text(encoding="utf-8")) if frozen.exists() else None
    if expected is None and not allow_freeze:
        raise SystemExit("No frozen manifest exists. Pass --freeze for the first acquisition.")
    output = data_root / tier
    output.mkdir(parents=True, exist_ok=True)
    identities = set()
    for other in TIERS:
        other_manifest = ROOT / "bench" / f"{other}-manifest.json"
        if other != tier and other_manifest.exists():
            identities.update(row["sha256"] for row in json.loads(other_manifest.read_text(encoding="utf-8")))
    observed = []
    for row in rows:
        target = output / row["name"]
        if not target.exists():
            download(row, target)
        size = target.stat().st_size
        if row.get("expected_bytes", size) != size:
            raise ValueError(f"Unexpected object length: {target.name}")
        with target.open("rb") as contents:
            first = contents.read(256).lstrip().lower()
            if first.startswith((b"<!doctype html", b"<html")) and target.suffix != ".html":
                raise ValueError(f"Download returned an HTML page: {target.name}")
            contents.seek(0)
            digest = hashlib.file_digest(contents, "sha256").hexdigest()
        if row.get("expected_sha256", digest) != digest:
            raise ValueError(f"Unexpected object digest: {target.name}")
        if digest in identities:
            raise ValueError(f"Duplicate input bytes: {target.name}")
        identities.add(digest)
        observed.append(dict(row, assignment=tier, bytes=size, sha256=digest))
        print(f"{target.name}  {size:,} bytes", flush=True)
    if expected is None:
        with frozen.open("x", encoding="utf-8", newline="\n") as manifest:
            json.dump(observed, manifest, ensure_ascii=False, indent=2)
            manifest.write("\n")
    elif expected != observed:
        raise ValueError(f"Input bytes or source recipe changed: {tier}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=TIERS)
    parser.add_argument("--freeze", action="store_true", help="write a manifest only if it does not exist")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data",
                        help="parent directory for downloaded tiers")
    args = parser.parse_args()
    acquire(args.tier, args.freeze, args.data_root)


if __name__ == "__main__":
    entrypoint(main, timed=False)
