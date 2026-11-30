"""Check whether a second Python thread runs while Metal mx.eval waits."""

from collections.abc import Callable
from ctypes import PyDLL, c_int, c_uint
from statistics import median
from sys import getswitchinterval, setswitchinterval
from threading import Event, Thread
from time import perf_counter, sleep

import mlx.core as mx

from experiments.collection_overlap import w160l8_exact
from manabot.backends import resolve
from manabot.env.observation import ObservationSpace
from scripts.bench_policy_input import tla_batch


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


def main() -> None:
    # PyDLL keeps the GIL during the libc sleep. Both controls leave the CPU idle.
    sleep_with_gil = PyDLL(None).usleep
    sleep_with_gil.argtypes = [c_uint]
    sleep_with_gil.restype = c_int
    settings = w160l8_exact()
    space = ObservationSpace(settings.observation)
    backend = resolve("mlx")
    backend.seed(40902)
    policy = backend.runtime.create_policy(
        space,
        settings.model,
        precision=settings.precision,
        bucketed_shapes=settings.bucketed_shapes,
        live_tokens=settings.live_tokens,
    ).to("mps")
    prepared = policy.prepare(tla_batch(space, 256), inference=True)
    previous = getswitchinterval()
    setswitchinterval(1.0)
    try:
        with mx.stream(policy.inference_device):
            policy.prepare_inference()
            mx.eval(*policy.forward_distribution(prepared))
            waits = [
                measure(lambda: mx.eval(*outputs))
                for outputs in (
                    policy.forward_distribution(prepared) for _ in range(10)
                )
            ]
        seconds = median(duration for duration, _ in waits)
        micros = round(seconds * 1_000_000)

        def hold_gil() -> None:
            if sleep_with_gil(micros) != 0:
                raise RuntimeError("usleep was interrupted")

        controls = {
            "PyDLL sleep": [measure(hold_gil) for _ in waits],
            "Python sleep": [measure(lambda: sleep(seconds)) for _ in waits],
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
