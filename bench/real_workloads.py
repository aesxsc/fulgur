"""Derive bounded block and individual-file inputs from a frozen real corpus."""
import hashlib
from pathlib import Path
import tarfile

BLOCK_BYTES = (4096, 65536)
SMALL_FILES = 32

# SHA-256 of ordered, sorted-key JSON rows as emitted by run.py.
DEVELOPMENT_V2 = {
    "small-file": (84, 402016, "921b08a74ef270d43539d6a67456727ef7a499ec7a9163a2349f1ed373cc4245"),
    "small-block": (77, 2650112, "aa81b57ddfdc5fa60be0bd4d82a9d9f0614439dfceddde99af838efa66e9bc49"),
}


def check_selection(workload, sizes, digest):
    if (len(sizes), sum(sizes), digest) != DEVELOPMENT_V2[workload]:
        raise ValueError(f"Derived development workload changed: {workload}")


def prepare(rows, corpus, output, workload):
    result = []

    def retain(name, payload, category):
        if Path(name).name != name or "\\" in name or name in (".", ".."):
            raise ValueError(f"Invalid workload member: {name}")
        with (output / name).open("xb") as destination:
            destination.write(payload)
        result.append(dict(name=name, category=category, bytes=len(payload),
                           sha256=hashlib.sha256(payload).hexdigest()))

    for row in rows:
        source = corpus / row["name"]
        with source.open("rb") as contents:
            if hashlib.file_digest(contents, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Corpus hash mismatch: {source}")
        if workload == "small-block":
            with source.open("rb") as contents:
                for index, size in enumerate(BLOCK_BYTES):
                    offset = row["bytes"] * (2 * index + 1) // 4
                    offset = min(offset, row["bytes"] - size)
                    if offset >= 0:
                        contents.seek(offset)
                        retain(f"{source.name}-{offset}-{size}.block", contents.read(size),
                               f"{row['category']}/{size // 1024} KiB")
        else:
            with tarfile.open(source, "r:") as archive:
                members = sorted((member for member in archive if member.isfile()
                                  and 0 < member.size <= 16384),
                                 key=lambda m: (m.size, m.name))
                count = min(len(members), SMALL_FILES)
                if count:
                    for index in range(count):
                        member = members[(2 * index + 1) * len(members) // (2 * count)]
                        with archive.extractfile(member) as contents:
                            retain(f"{source.stem}-{member.name}", contents.read(), row["category"])
    if not result:
        raise ValueError(f"No eligible inputs for {workload}")
    return result

