"""Time native vector steps and slot refills, hashing each batch's outcomes."""

import argparse
from contextlib import closing
import hashlib
import json
import random
from time import perf_counter

import numpy as np

from manabot.env.observation import ObservationSpace, step_buffers
import managym
from managym.recording import RecordedVectorEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-allocator", choices=("system", "mimalloc"))
    parser.add_argument("--streams", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= args.streams:
        parser.error("threads must be between 1 and streams")
    if managym.ALLOCATION_COUNTING:
        parser.error(
            "allocation counting is enabled; rebuild without the benchmark feature"
        )
    if args.expect_allocator and args.expect_allocator != managym.NATIVE_ALLOCATOR:
        parser.error(
            f"expected allocator {args.expect_allocator}, loaded {managym.NATIVE_ALLOCATOR}"
        )

    streams = args.streams
    batches = 128
    seed = 24
    rng = random.Random(seed)
    space = ObservationSpace()
    buffers = step_buffers(streams)
    setup = managym.GameSetup(
        [
            managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
            for key in ("ur_lessons", "gw_allies")
        ]
    )
    digest = hashlib.sha256()
    seconds = 0.0
    with closing(
        RecordedVectorEnv(num_envs=streams, seed=seed, threads=args.threads)
    ) as env:
        env.set_observation_layout(buffers, layout=space.layout)
        env.reset_all_into_buffers(setup)
        for _ in range(batches):
            done = np.flatnonzero(
                (buffers["terminated"] > 0) | (buffers["truncated"] > 0)
            )
            if done.size:
                start = perf_counter()
                env.load_slots_into_buffers(
                    [managym.SlotLoad.fresh(int(s)) for s in done]
                )
                seconds += perf_counter() - start
            rows = env.observation_rows()
            counts: dict[int, list[int]] = {}
            for batch, _ in rows:
                if id(batch) not in counts:
                    counts[id(batch)] = batch.action_counts
            action_counts = [counts[id(batch)][index] for batch, index in rows]
            actions = [rng.randrange(count) for count in action_counts]
            digest.update(np.asarray(action_counts, dtype="<u4"))
            digest.update(np.asarray(actions, dtype="<u4"))
            start = perf_counter()
            env.step_into_buffers(actions)
            seconds += perf_counter() - start
            digest.update(buffers["terminated"])
            digest.update(buffers["rewards"])
    steps = batches * streams
    print(
        json.dumps(
            {
                "allocator": managym.NATIVE_ALLOCATOR,
                "streams": streams,
                "threads": args.threads,
                "steps": steps,
                "seconds": seconds,
                "steps_per_s": steps / seconds,
                "digest": digest.hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
