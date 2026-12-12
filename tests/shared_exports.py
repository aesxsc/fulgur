"""Check that the Linux shared library exports only its public C API."""
from pathlib import Path
import re
import subprocess
import sys


nm, library, *headers = sys.argv[1:]
expected = set()
for header in headers:
    expected.update(re.findall(r"^FG_API\b[^;]*?\b(fg_\w+)\s*\(",
                               Path(header).read_text(encoding="utf-8"), re.MULTILINE))
assert expected, "no public declarations found"
symbols = subprocess.check_output(
    [nm, "--dynamic", "--defined-only", "--format=posix", library],
    text=True,
)
actual = {line.split()[0] for line in symbols.splitlines()}
assert actual == expected, (
    f"Missing exports: {sorted(expected - actual)}\n"
    f"Unexpected exports: {sorted(actual - expected)}"
)
