"""Unit tests for release/winget.py portable ZIP WinGet manifest generation."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
WINGET = ROOT / "release" / "winget.py"


class WingetManifestTest(unittest.TestCase):
    def _make_zip(self, directory: Path, name: str, *, exe_bytes: bytes = b"MZfake-pe",
                  write_sums: bool = True, bad_sum: bool = False) -> tuple[Path, str]:
        archive = directory / name
        stem = archive.stem
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(f"{stem}/bin/fulgur.exe", exe_bytes)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if write_sums:
            recorded = ("0" * 64) if bad_sum else digest
            (directory / "SHA256SUMS").write_text(f"{recorded}  {name}\n", encoding="ascii")
        return archive, digest

    def test_generates_portable_zip_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, digest = self._make_zip(root, "Fulgur-0.1.0-windows-x64.zip")
            url = "https://github.com/example/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-windows-x64.zip"
            out = root / "winget"
            res = subprocess.run([sys.executable, str(WINGET), str(archive), url, str(out)],
                                 capture_output=True, text=True, check=True)
            manifest_dir = Path(res.stdout.strip())
            self.assertEqual(manifest_dir, out / "manifests/f/Fulgur/Fulgur/0.1.0")
            installer = (manifest_dir / "Fulgur.Fulgur.installer.yaml").read_text(encoding="utf-8")
            self.assertIn("InstallerType: zip", installer)
            self.assertIn("NestedInstallerType: portable", installer)
            self.assertIn(f"InstallerSha256: {digest.upper()}", installer)
            self.assertIn("Fulgur-0.1.0-windows-x64\\\\bin\\\\fulgur.exe", installer)
            self.assertIn("PortableCommandAlias: fulgur", installer)
            self.assertIn("winget-manifest.installer.1.28.0.schema.json", installer)
            self.assertIn("ManifestVersion: 1.28.0", installer)
            version_manifest = (manifest_dir / "Fulgur.Fulgur.yaml").read_text(encoding="utf-8")
            locale_manifest = (manifest_dir / "Fulgur.Fulgur.locale.en-US.yaml").read_text(encoding="utf-8")
            self.assertIn("ManifestVersion: 1.28.0", version_manifest)
            self.assertIn("ManifestVersion: 1.28.0", locale_manifest)

    def test_rejects_mismatched_checksum_and_bad_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, _ = self._make_zip(root, "Fulgur-0.1.0-windows-x64.zip", bad_sum=True)
            url = "https://github.com/example/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-windows-x64.zip"
            bad = subprocess.run([sys.executable, str(WINGET), str(archive), url, str(root / "out")],
                                 capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("SHA256SUMS", bad.stderr)

            archive2, _ = self._make_zip(root, "Fulgur-0.1.0-windows-x64.zip", bad_sum=False)
            http_url = "http://github.com/example/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-windows-x64.zip"
            bad_url = subprocess.run([sys.executable, str(WINGET), str(archive2), http_url, str(root / "out2")],
                                     capture_output=True, text=True)
            self.assertNotEqual(bad_url.returncode, 0)


if __name__ == "__main__":
    unittest.main()
