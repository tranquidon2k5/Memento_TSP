from __future__ import annotations

import contextlib
import time
from typing import Iterator, Tuple


@contextlib.contextmanager
def time_block() -> Iterator[Tuple[float, float]]:
    start = time.perf_counter()
    yield (start, 0.0)
    end = time.perf_counter()
    _ = end - start



