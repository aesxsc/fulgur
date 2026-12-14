"""Acquire real-world Fulgur tiers and verify or freeze their byte manifests."""
import argparse
import bz2
import gzip
import hashlib
import json
import lzma
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import zipfile
import zlib
from urllib.request import Request, urlopen

from exclusive import entrypoint

ROOT = Path(__file__).resolve().parents[1]
V2 = ("real-general-v2-dev", "real-general-v2-holdout")
V1 = ("real-general-v1-dev", "real-general-v1-holdout")
GENERAL_TIERS = V1 + V2
TIERS = ("real-dev", "real-extended", "real-specialized", "real-holdout", "real-holdout-media",
         "real-sustained", *GENERAL_TIERS)


def fingerprint(path):
    with path.open("rb") as contents:
        return path.stat().st_size, hashlib.file_digest(contents, "sha256").hexdigest()


def zip_collection(archive, output, row):
    suffixes = set(row["suffixes"])
    minimum = row.get("min_member_bytes", 1)
    maximum = row.get("max_member_bytes", 64 << 20)
    with tarfile.open(fileobj=output, mode="w|", format=tarfile.USTAR_FORMAT) as container:
        count = 0
        names = set()
        for member in sorted(archive.infolist(), key=lambda item: item.filename):
            path = PurePosixPath(member.filename)
            if (member.is_dir() or (row.get("root_members_only") and len(path.parts) != 1)
                    or not member.filename.startswith(row.get("prefix", ""))
                    or path.suffix.lower() not in suffixes
                    or not minimum <= member.file_size <= maximum):
                continue
            if "\\" in path.name or path.name in names:
                raise ValueError(f"Duplicate collection member: {path.name}")
            names.add(path.name)
            entry = tarfile.TarInfo(path.name)
            entry.size = member.file_size
            with archive.open(member) as contents:
                container.addfile(entry, contents)
            count += 1
            if count == row.get("member_limit"):
                break
        if not count:
            raise ValueError(f"No eligible members: {row['name']}")


def unpack_deb_data(source, output):
    with source.open("rb") as archive:
        if archive.read(8) != b"!<arch>\n":
            raise ValueError("Invalid Debian archive")
        while header := archive.read(60):
            if len(header) != 60 or header[58:] != b"`\n":
                raise ValueError("Invalid archive member header")
            name = header[:16].strip().rstrip(b"/")
            size = int(header[48:58])
            if size < 0:
                raise ValueError("Negative archive member size")
            if name != b"data.tar.xz":
                archive.seek(size + (size % 2), 1)
                continue
            decompressor = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
            while size:
                block = archive.read(min(size, 1 << 20))
                if not block or decompressor.eof:
                    raise ValueError("Truncated or oversized data.tar.xz")
                size -= len(block)
                output.write(decompressor.decompress(block, 1 << 20))
                while not decompressor.eof and not decompressor.needs_input:
                    output.write(decompressor.decompress(b"", 1 << 20))
            if not decompressor.eof or decompressor.unused_data:
                raise ValueError("Invalid data.tar.xz size")
            return
    raise ValueError("Missing data.tar.xz")


def materialize(source, output, row):
    transform = row.get("transform", "identity")
    if transform in ("zip-member", "zip-collection"):
        with zipfile.ZipFile(source) as archive:
            if transform == "zip-collection":
                zip_collection(archive, output, row)
            else:
                with archive.open(row["member"]) as contents:
                    shutil.copyfileobj(contents, output, 1 << 20)
    elif transform == "tar-member":
        with tarfile.open(source, "r|*") as archive:
            for entry in archive:
                if entry.isfile() and entry.name == row["member"]:
                    with archive.extractfile(entry) as contents:
                        shutil.copyfileobj(contents, output, 1 << 20)
                    return
        raise ValueError(f"Missing archive member: {row['member']}")
    elif transform == "deb-data-xz":
        unpack_deb_data(source, output)
    else:
        opener = {"identity": open, "gunzip": gzip.open, "bunzip2": bz2.open, "unxz": lzma.open}.get(transform)
        if opener is None:
            raise ValueError(f"Unknown transformation: {transform}")
        with opener(source, "rb") as contents:
            shutil.copyfileobj(contents, output, 1 << 20)


def verify_edition_families():
    families = {}
    for tier in V1:
        for row in general_recipe(tier):
            for kind in ("family", "url"):
                key = kind, row[kind]
                if families.setdefault(key, tier) != tier:
                    raise ValueError(f"{kind} crosses development and holdout: {row[kind]}")


def general_recipe(tier):
    path = ROOT / "bench" / f"{tier}-sources.json"
    return json.loads(path.read_text(encoding="utf-8"))


def verify_v2():
    """Edition 2 is a view over same-side frozen inputs plus new families."""
    history = {}
    seen = {}
    for path in (ROOT / "bench").glob("*-manifest.json"):
        tier = path.name.removesuffix("-manifest.json")
        if tier in V2:
            continue
        side = "holdout" if "holdout" in tier or tier.startswith("validation") else "dev"
        for row in json.loads(path.read_bytes()):
            history[tier, row["name"]] = row
            for field in ("sha256", "source_sha256", "family", "url"):
                if field in row:
                    seen.setdefault(row[field], set()).add(side)
            for url in row.get("sources", []):
                seen.setdefault(url, set()).add(side)
    editions = {}
    for tier in V2:
        side = tier.rsplit("-", 1)[1]
        rows = json.loads((ROOT / "bench" / f"{tier}-manifest.json").read_bytes())
        names, hashes = set(), set()
        for row in rows:
            name = row["name"]
            if (name in names or row["sha256"] in hashes or row["assignment"] != tier
                    or not name or Path(name).name != name or name in (".", "..") or "\\" in name):
                raise ValueError(f"Invalid or duplicate input in {tier}: {name}")
            names.add(name)
            hashes.add(row["sha256"])
            if "reuse" in row:
                original = history[row["reuse"], name]
                if any(row[k] != original[k] for k in ("bytes", "sha256", "url", "family", "source_sha256")
                       if k in original):
                    raise ValueError(f"Invalid historical reference: {name}")
            for field in ("family", "url", "sha256", "source_sha256"):
                if seen.setdefault(row[field], {side}) != {side}:
                    raise ValueError(f"{field} crosses development and validation: {name}")
        editions[tier] = rows
    return editions


def acquire_v2(tier, data_root, reuse_roots, screen):
    rows = verify_v2()[tier]
    output = data_root / tier
    output.mkdir(parents=True, exist_ok=True)
    selected = []
    for row in rows:
        if screen and "screen" not in row["workloads"]:
            continue
        target = output / row["name"]
        if "reuse" in row and not target.exists() and not target.is_symlink():
            originals = (root / row["reuse"] / row["name"] for root in (data_root, *reuse_roots))
            original = next((path for path in originals if path.is_file()), None)
            if original:
                if fingerprint(original) != (row["bytes"], row["sha256"]):
                    raise ValueError(f"Historical input changed: {original}")
                try:
                    target.symlink_to(original.resolve(strict=True))
                except OSError:
                    target.hardlink_to(original)
                print(f"{target.name}  {row['bytes']:,} bytes (reused)", flush=True)
                continue
        selected.append(row)
    recipes = [{k: v for k, v in row.items() if k not in OBSERVED} for row in selected]
    acquire_general(tier, data_root, recipes, selected)


OBSERVED = ("assignment", "bytes", "sha256", "source_bytes", "source_sha256")


def acquire_general(tier, data_root, rows, expected):
    verify_edition_families()
    output = data_root / tier
    output.mkdir(parents=True, exist_ok=True)
    cache = data_root / ".real-sources"
    cache.mkdir(exist_ok=True)
    verified_sources = {}
    if expected is not None:
        recipes = [{k: v for k, v in row.items()
                    if k not in OBSERVED}
                   for row in expected]
        if rows != recipes:
            raise ValueError(f"Frozen source recipes changed: {tier}")
    observed = []
    for index, row in enumerate(rows):
        target = output / row["name"]
        if target.parent != output or target.name != row["name"]:
            raise ValueError(f"Invalid output name: {row['name']}")
        frozen = expected[index] if expected is not None else None
        if frozen is not None and (target.exists() or target.is_symlink()):
            size, digest = fingerprint(target)
            if (size, digest) != (frozen["bytes"], frozen["sha256"]):
                raise ValueError(f"Frozen input changed: {target}")
            observed.append(frozen)
        else:
            key = hashlib.sha256(row["url"].encode("utf-8")).hexdigest()
            source = cache / key
            if not source.exists():
                request = dict(name=target.name, url=row["url"])
                if frozen is not None:
                    request["expected_bytes"] = frozen["source_bytes"]
                download(request, source)
            if key not in verified_sources:
                verified_sources[key] = fingerprint(source)
            source_size, source_digest = verified_sources[key]
            if frozen is not None and (source_size, source_digest) != (
                    frozen["source_bytes"], frozen["source_sha256"]):
                raise ValueError(f"Source object changed: {row['url']}")
            if tier in V2 and row.get("transform", "identity") == "identity":
                if (source_size, source_digest) != (frozen["bytes"], frozen["sha256"]):
                    raise ValueError(f"Invalid identity transformation: {target}")
                target.hardlink_to(source)
                print(f"{target.name}  {source_size:,} bytes", flush=True)
                observed.append(frozen)
                continue
            temporary = output / (target.name + ".part")
            try:
                with temporary.open("wb") as contents:
                    materialize(source, contents, row)
                size, digest = fingerprint(temporary)
                with temporary.open("rb") as contents:
                    prefix = contents.read(256).lstrip().lower()
                if not size or (prefix.startswith((b"<!doctype html", b"<html"))
                                and target.suffix != ".html"):
                    raise ValueError(f"Empty source or unexpected HTML response: {row['url']}")
                result = dict(row, assignment=tier, bytes=size, sha256=digest,
                              source_bytes=source_size, source_sha256=source_digest)
                if frozen is not None and result != frozen:
                    raise ValueError(f"Frozen transformation changed: {target}")
                temporary.replace(target)
                observed.append(result)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"{target.name}  {size:,} bytes", flush=True)
    return observed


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


def acquire(tier, allow_freeze, data_root, reuse_roots=(), screen=False):
    if tier in V2:
        return acquire_v2(tier, data_root, reuse_roots, screen)
    rows = (general_recipe(tier) if tier in GENERAL_TIERS else
            json.loads((ROOT / "bench/real-sources.json").read_text(encoding="utf-8"))[tier])
    frozen = ROOT / "bench" / f"{tier}-manifest.json"
    expected = json.loads(frozen.read_text(encoding="utf-8")) if frozen.exists() else None
    if expected is None and not allow_freeze:
        raise SystemExit("No frozen manifest exists. Pass --freeze for the first acquisition.")
    if tier in GENERAL_TIERS:
        observed = acquire_general(tier, data_root, rows, expected)
        historical = set()
        other_edition_sources = set()
        for other_manifest in (ROOT / "bench").glob("*-manifest.json"):
            other = other_manifest.name.removesuffix("-manifest.json")
            if other != tier and other not in V2:
                entries = json.loads(other_manifest.read_text(encoding="utf-8"))
                historical.update(row["sha256"] for row in entries)
                if other in GENERAL_TIERS:
                    other_edition_sources.update(row["source_sha256"] for row in entries)
        for row in observed:
            if row["sha256"] in historical or row["source_sha256"] in other_edition_sources:
                raise ValueError(f"Duplicate corpus material: {row['name']}")
            historical.add(row["sha256"])
        write_manifest(frozen, expected, observed)
        return
    output = data_root / tier
    output.mkdir(parents=True, exist_ok=True)
    identities = set()
    for other in TIERS:
        other_manifest = ROOT / "bench" / f"{other}-manifest.json"
        if other != tier and other not in V2 and other_manifest.exists():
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
    write_manifest(frozen, expected, observed)


def write_manifest(frozen, expected, observed):
    if expected is None:
        with frozen.open("x", encoding="utf-8", newline="\n") as manifest:
            json.dump(observed, manifest, ensure_ascii=False, indent=2)
            manifest.write("\n")
    elif expected != observed:
        raise ValueError(f"Input bytes or source recipe changed: {frozen.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=TIERS)
    parser.add_argument("--freeze", action="store_true", help="write a manifest only if it does not exist")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data",
                        help="parent directory for downloaded tiers")
    parser.add_argument("--reuse-root", type=Path, action="append", default=[],
                        help="also look for existing immutable historical tiers here (edition 2)")
    parser.add_argument("--screen", action="store_true", help="only acquire edition 2 screening inputs")
    args = parser.parse_args()
    if args.screen and args.tier != V2[0]:
        parser.error("--screen requires real-general-v2-dev")
    if args.reuse_root and args.tier not in V2:
        parser.error("--reuse-root requires edition 2")
    acquire(args.tier, args.freeze, args.data_root, args.reuse_root, args.screen)


if __name__ == "__main__":
    entrypoint(main, timed=False)
