"""Check whether a second Python thread runs while Metal mx.eval waits."""

from collections.abc import Callable
from statistics import median
from sys import getswitchinterval, setswitchinterval
from threading import Event, Thread
from time import perf_counter, sleep

import mlx.core as mx


def measure(operation: Callable[[], None]) -> tuple[float, bool]:
    ready, begin = Event(), Event()
    ran_at: list[float] = []

    def worker() -> None:
        ready.set()
        begin.wait()
        ran_at.append(perf_counter())

    thread = Thread(target=worker)
    thread.start()
    ready.wait()
    start = perf_counter()
    begin.set()
    operation()
    stop = perf_counter()
    thread.join()
    return stop - start, start < ran_at[0] < stop


def metal_graph(source: mx.array, weights: mx.array) -> mx.array:
    value = source
    for _ in range(24):
        value = mx.tanh(value @ weights)
    return value


def hold_gil(seconds: float) -> None:
    stop = perf_counter() + seconds
    while perf_counter() < stop:
        pass


def main() -> None:
    mx.set_default_device(mx.gpu)
    source = mx.full((2048, 2048), 0.001)
    weights = mx.random.normal(source.shape) * 0.01
    mx.eval(source, weights, metal_graph(source, weights))
    # A fixed, long timeslice makes the Python loop a negative control.
    previous = getswitchinterval()
    setswitchinterval(1.0)
    try:
        waits = [
            measure(lambda: mx.eval(graph))
            for graph in (metal_graph(source, weights) for _ in range(10))
        ]
        seconds = median(duration for duration, _ in waits)
        controls = {
            "Python loop": [measure(lambda: hold_gil(seconds)) for _ in waits],
            "sleep": [measure(lambda: sleep(seconds)) for _ in waits],
        }
    finally:
        setswitchinterval(previous)
    for name, results in {"mx.eval": waits, **controls}.items():
        duration_ms = 1000 * median(duration for duration, _ in results)
        print(
            f"{name}: {sum(ran for _, ran in results)}/{len(results)}, {duration_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()
