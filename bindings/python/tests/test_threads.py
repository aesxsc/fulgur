from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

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
