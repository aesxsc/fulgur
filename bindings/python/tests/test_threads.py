from concurrent.futures import ThreadPoolExecutor
import os
from threading import Barrier

import pytest

import fulgur as fg


def test_independent_encoders():
    barrier = Barrier(4)

    def work(index):
        with fg.Encoder("fast", "cpu") as enc:
            barrier.wait(timeout=10)
            for i in range(8):
                data = bytes([index, i]) * 65537
                assert fg.decompress(enc.compress(data, checked=bool(i % 2))) == data

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work, range(4)))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork required")
def test_one_shot_cache_survives_fork():
    sample = b"fork-safety-sample-" * 4096
    packed_parent = fg.compress(sample, level="high", backend="cpu")
    assert fg.decompress(packed_parent) == sample

    pid = os.fork()
    if pid == 0:
        try:
            packed_child = fg.compress(sample, level="high", backend="cpu")
            assert fg.decompress(packed_child) == sample
            fg.clear_cache()
            os._exit(0)
        except BaseException:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    fg.clear_cache()
