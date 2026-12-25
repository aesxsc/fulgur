"""Check the CUDA images shipped in a portable Linux runtime and static SDK."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys


# The release includes the encoder, decoder and all three Max Ratio objects.
MODULES = ("gpu", "cuda_decoder", "fbw", "fbw_lz", "libcubwt")
IMAGES = ("75.cubin", "80.cubin", "89.cubin", "90.cubin", "100.cubin", "120.cubin", "75.ptx")


def inventory(path, sdk):
    images = Counter()
    for option in ("-lelf", "-lptx"):
        listing = subprocess.check_output(["cuobjdump", option, str(path)], text=True)
        member = None
        for line in listing.splitlines():
            if sdk and line.startswith("member "):
                member = line.rstrip(":").rsplit(":", 1)[-1]
            match = re.search(r"\.sm_(\d+\.(?:cubin|ptx))$", line.strip())
            if match:
                images[member, match[1]] += 1
    return images


def verify(runtime, library):
    for path, sdk in ((runtime, False), (library, True)):
        # Only the static library retains object boundaries after stripping.
        expected = Counter((module + ".cu.o" if sdk else None, image)
                           for module in MODULES for image in IMAGES)
        missing = expected - inventory(path, sdk)
        if missing:
            details = ", ".join(f"{member or 'runtime'} sm_{image} x{count}"
                                for (member, image), count in missing.items())
            raise ValueError(f"{path} missing CUDA images: {details}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    try:
        verify(args.runtime, args.library)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))
    print("Portable CUDA images verified in runtime and SDK")
