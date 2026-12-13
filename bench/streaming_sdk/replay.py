"""Compare bounded CUDA High SDK streams and optionally nvCOMP streams."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from exclusive import guarded
from scratch import verify_stdout
from stream_compare import sha256

MANIFEST = BENCH / "real-general-v1-dev-manifest.json"
ARCHIVE_LIMIT = 1280 << 20


def linux_peak_rss(pid):
    # getrusage can retain the launcher's peak RSS across fork and exec.
    status = Path(f"/proc/{pid}/status")
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            _, kib, units = line.split()
            if units == "kB":
                return int(kib) * 1024
    raise ValueError(f"Missing Linux peak RSS in {status}")


def replay(args, entries):
    probes = (args.baseline.resolve(), args.candidate.resolve())
    decoder = args.decoder.resolve()
    cases = list(enumerate(args.file or entries))
    if args.reverse:
        cases.reverse()
    for _, name in cases:
        source = args.corpus / name
        pin = entries[name]
        if source.stat().st_size != pin["bytes"] or sha256(source) != pin["sha256"]:
            raise ValueError(f"Source differs from manifest: {name}")

    trials = []
    with tempfile.TemporaryDirectory(prefix="fulgur-streaming-", dir=args.scratch_root) as scratch:
        archive = Path(scratch) / "archive.fg"
        for index, name in cases:
            source = args.corpus / name
            first = (index + args.reverse) % 2
            archive_reference = None
            for arm in (first, 1 - first):
                nvcomp = args.nvcomp if arm == 1 else None
                codec = [nvcomp] if nvcomp else []
                decode = ([probes[arm], "decode", nvcomp, archive] if nvcomp else
                          [decoder, "-q", "-d", "-c", archive])
                for sampling, calls in (("time", 2), ("sample", 1)):
                    command = [probes[arm], sampling, *codec, archive, *([source] * calls)]
                    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          text=True) as child:
                        try:
                            init_ms = float(child.stdout.readline())
                            for call in range(calls):
                                wall, first_payload, size, host, device = child.stdout.readline().split()
                                size = int(size)
                                peak_host = int(host)
                                if sampling == "sample" and sys.platform == "linux":
                                    peak_host = linux_peak_rss(child.pid)
                                if size != archive.stat().st_size or not 0 < size <= ARCHIVE_LIMIT:
                                    raise ValueError(f"Invalid archive size: {name} ({size} bytes)")
                                digest = sha256(archive)
                                if not nvcomp:
                                    if archive_reference is not None and digest != archive_reference:
                                        raise ValueError(f"Fulgur archive differs from other trials: {name}")
                                    archive_reference = digest
                                decode_seconds = verify_stdout(
                                    decode, source, expected_sha256=entries[name]["sha256"])
                                archive.unlink()
                                trials.append(dict(file=name, arm=arm, call=call, init_ms=init_ms,
                                                   device_sample=sampling == "sample",
                                                   encode_ms=float(wall), first_payload_ms=float(first_payload),
                                                   decode_pipe_ms=1000 * decode_seconds,
                                                   peak_host_bytes=peak_host, sampled_device_bytes=int(device),
                                                   archive_size=size, archive_sha256=digest))
                                child.stdin.write("\n")
                                child.stdin.flush()
                            if child.wait():
                                raise subprocess.CalledProcessError(child.returncode, command)
                        except BaseException:
                            child.kill()
                            raise
            print(f"Verified {name}", flush=True)

    report = dict(boundary="SDK named-input callback to one bounded scratch archive",
                  corpus_root=str(args.corpus.resolve()), scratch_root=str(args.scratch_root.resolve()),
                  manifest_sha256=sha256(MANIFEST), reverse=args.reverse,
                  categories={name: entries[name]["category"] for _, name in cases},
                  nvcomp=args.nvcomp,
                  decode_boundary="process-cold scratch archive to verified bounded stdout",
                  peak_host_metric="VmHWM" if sys.platform == "linux" else "probe",
                  probe_sha256=[sha256(path) for path in probes], decoder_sha256=sha256(decoder), trials=trials)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    entries = {row["name"]: row for row in json.loads(MANIFEST.read_text(encoding="utf-8"))}
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "decoder", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--nvcomp", choices=("lz4", "zstd", "gdeflate"),
                        help="use the nvCOMP probe as the candidate arm")
    parser.add_argument("--file", action="append", choices=entries,
                        help="run only this development input, repeat to select several")
    args = parser.parse_args()
    return guarded(lambda: replay(args, entries), conditions=args.output.with_suffix(".conditions.json"),
                   label="streaming-sdk-gate")


if __name__ == "__main__":
    raise SystemExit(main())
