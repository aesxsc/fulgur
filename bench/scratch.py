"""Bounded development archive storage and byte-exact pipe verification."""

import hashlib
import subprocess
from threading import Thread
import time

CHUNK_BYTES = 1 << 20
MEMORY_RESERVE = 4 << 30


def archive_in_memory(command, limit, *, env=None, memory=None, stdin=None, stderr=None):
    """Capture an encoded archive without an on-disk output or an unbounded pipe read."""
    import psutil

    if psutil.virtual_memory().available < limit + MEMORY_RESERVE:
        raise RuntimeError("Insufficient available RAM for the scratch cap and 4 GiB reserve")
    chunks = []
    size = 0
    start = time.perf_counter()
    with subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE,
                          stderr=stderr, env=env) as child:
        try:
            while chunk := child.stdout.read(CHUNK_BYTES):
                size += len(chunk)
                if size > limit:
                    raise RuntimeError("Archive exceeded the memory scratch cap")
                if len(chunks) % 16 == 0 and psutil.virtual_memory().available < MEMORY_RESERVE:
                    raise RuntimeError("Available RAM fell below the 4 GiB reserve")
                chunks.append(chunk)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)
        except BaseException:
            child.kill()
            raise
        elapsed = time.perf_counter() - start
        if memory is not None:
            from windows_memory import peak_working_set
            memory.append(peak_working_set(child))
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return elapsed, chunks, size, digest.hexdigest()


def verify_stdout(command, expected, *, chunks=None, expected_sha256=None, memory=None):
    """Compare every decoder output byte with the original while draining the pipe."""
    digest = hashlib.sha256() if expected_sha256 is not None else None
    input_errors = []
    with expected.open("rb") as source:
        start = time.perf_counter()
        with subprocess.Popen(command, stdin=subprocess.PIPE if chunks is not None else None,
                              stdout=subprocess.PIPE) as child:
            def feed_archive():
                try:
                    with child.stdin:
                        child.stdin.writelines(chunks)
                except OSError as error:
                    input_errors.append(error)

            feeder = None
            if chunks is not None:
                feeder = Thread(target=feed_archive)
                feeder.start()
            try:
                while block := source.read(CHUNK_BYTES):
                    if block != child.stdout.read(len(block)):
                        raise RuntimeError(f"Decoded bytes differ from {expected.name}")
                    if digest is not None:
                        digest.update(block)
                if child.stdout.read(1):
                    raise RuntimeError(f"Decoded output is longer than {expected.name}")
                if child.wait():
                    raise subprocess.CalledProcessError(child.returncode, command)
                if feeder is not None:
                    feeder.join()
                if input_errors:
                    raise RuntimeError("Decoder did not consume the supplied archive") from input_errors[0]
                if digest is not None and digest.hexdigest() != expected_sha256:
                    raise RuntimeError(f"Input SHA-256 mismatch: {expected.name}")
                elapsed = time.perf_counter() - start
                if memory is not None:
                    from windows_memory import peak_working_set
                    memory.append(peak_working_set(child))
            except BaseException:
                # A decoder may be blocked on either pipe when verification fails.
                child.kill()
                raise
            finally:
                if feeder is not None:
                    feeder.join()
    return elapsed
