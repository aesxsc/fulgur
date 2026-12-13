"""Exercise the manifest generator without publishing or executing an installer."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "release" / "scoop.py"


class ScoopTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.archive = self.root / "Fulgur-0.1.0-beta.1-windows-x64-cpu.zip"
        self.target = self.root / "bucket" / "fulgur.json"

    def package(self, member="bin/fulgur.exe", data=b"MZfixture"):
        with zipfile.ZipFile(self.archive, "w") as package:
            package.writestr(f"{self.archive.stem}/{member}", data)
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.archive.with_suffix(".zip.sha256").write_bytes(
            f"{digest}  {self.archive.name}\r\n".encode("ascii"))
        return digest

    def generate(self, repository="example/fulgur", valid=False):
        result = subprocess.run([sys.executable, SCRIPT, self.archive, repository, self.root],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
        self.assertEqual(self.target.exists(), valid)

    def test_portable_zip(self):
        digest = self.package()
        self.generate(valid=True)
        first = self.target.read_bytes()
        manifest = json.loads(first)
        self.assertEqual(manifest["version"], "0.1.0-beta.1")
        self.assertEqual(manifest["bin"], "bin\\fulgur.exe")
        self.assertEqual(manifest["architecture"], {"64bit": {
            "url": f"https://github.com/example/fulgur/releases/download/v0.1.0-beta.1/{self.archive.name}",
            "hash": digest, "extract_dir": self.archive.stem,
        }})
        self.generate(valid=True)
        self.assertEqual(self.target.read_bytes(), first)

    def test_bad_input(self):
        self.package()
        self.generate("example/fulgur?other")
        with self.archive.open("ab") as file:
            file.write(b"changed")
        self.generate()
        self.package(member="fulgur.exe")
        self.generate()
        self.package(data=b"invalid")
        self.generate()
        for flavor in ("cpu-sdk", "cuda"):
            self.archive = self.root / f"Fulgur-0.1.0-windows-x64-{flavor}.zip"
            self.package()
            self.generate()


if __name__ == "__main__":
    unittest.main()
