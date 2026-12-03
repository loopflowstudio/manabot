# MTG-690 isolated step measurements

## Performance review decision

Advance. On the same M4 Max, isolated stepping dropped from 45.914 to 36.090 billion retired instructions for the same 117,146 decisions. The remaining gap to the candidate strict writer was about 72 instructions per decision. A separate 1 ms CPU profile of the candidate found no frame construction, fingerprinting or frame serialization in 802 main-thread samples. Scalar stepping and search each retired fewer instructions than either base run. The scalar elapsed time fell within the base repeat range. The search score digests, legal action counts, simulations and cap hits matched.

The first candidate run showed a greater-than-twofold saddle step time from size 4 to 8 (11.8 to 26.8 µs). Across nine further runs, the median saddle times were 11.0, 13.6 and 18.3 µs at sizes 4, 8 and 16. None of the 15 vector checkpoints doubled in median time at either size doubling. All nine runs matched the base observation and vector work rows. The initial large-board slowdown did not reproduce consistently under contention. Unjournaled fixtures still pay for one snapshot after an edit, and recovering a failed slot still replays its committed actions from the retained boundary. Failure latency and end-to-end training throughput were unmeasured. The debug oracles below verified the pre-action frame on failure and zero frame projections on success. No measured per-step diagnostic bottleneck remains.

## Implemented and measured

Pass start `fc8149af4644`. Commit `01de86e19` defers the entire diagnostic frame until an isolated slot fails. A dealt game marks the length of its existing action journal. A loaded game retains its shared source snapshot and restore options, then replays only the committed suffix. An unjournaled scenario takes one snapshot at its first isolated action after an edit. A recoverable writer overflow uses the same pre-action boundary even at terminal.

| Workload | Candidate elapsed | Candidate retired instructions |
|---|---:|---:|
| Scalar steps | 2.268 s | 35,889,553,936 |
| Search, summed replies | 38.504 s | 640,113,862,720 |
| Strict writer | 2.257 s | 36,081,481,719 |
| Strict with explicit frame JSON | 2.890 s | 45,658,359,948 |
| Isolated writer | 2.282 s | 36,089,935,271 |

Isolated stepping used **21.4% fewer instructions** than the measured base and 0.023% more than the candidate strict writer. All three writer arms and scalar stepping completed 512 games and 117,146 decisions with the original digest and zero caps. Search matched all three full score digests, per-decision action counts, simulation counts and cap hits. Worst search reply was 0.947 s. These numbers cover native stepping.

All 90 deterministic large-board work rows and both behavior digests matched the originals below. At sizes 4, 8 and 16, mixed priority took 28, 42 and 54 µs, choices object took 29, 31 and 47 µs, and crew took 24, 28 and 37 µs. Each fixed-state sample starts with an unjournaled fixture and pays for its first diagnostic snapshot. The mixed-priority and crew samples were slower than baseline. The one-minute load average during the release run was 152.

The scoped `verify_plan.py run --base fc8149af4644` passed in 179.924 s, with 337 Rust tests and 284 Python tests including the one- and two-worker overflow oracle. Successful isolated steps projected zero frames. A gameplay error after mutation, a caught panic, a restored object-bearing decision and both ordinary and terminal overflow returned the exact pre-action scalar JSON. The six additional training replay and binding checks passed in 2.04 s, the public API check in 0.98 s, and the payment-cache and object-bound snapshot oracles in 0.41 s. All four debug `bench_states` self-tests passed in 2.08 s (36.11 s including compilation).

## Compression check

All 42 focused native vector and snapshot replay tests passed after compression. The terminal writer overflow oracle starts from a journaled snapshot with a forced action and compares the recovered JSON to the independently stepped scalar game. Release measurements above refer to `01de86e19`.

## Publication check

After syncing with GitHub `main` at `613950d14`, all 47 native vector and snapshot tests passed. The rebuilt Python extension passed 65 native capacity, vector snapshot and recording tests. Rust formatting and the public API snapshot passed. Release benchmarks were measured before this sync.

## Release controls

Measured 2026-12-03 on an Apple M4 Max, 16 CPUs, Rust 1.98.1. The one-minute load average was 111 at entry. Timings below are descriptive. The Task base and pre-implementation engine are both `7b115505fe9a`. Two runs of the same optimized binaries establish repeatability before an engine change.

| Workload | Benchmark elapsed, base / repeat | Process wall, base / repeat | Retired instructions, base / repeat |
|---|---:|---:|---:|
| `bench_steps` | 2.321 / 2.245 s | 2.97 / 2.25 s | 36,021,436,872 / 35,983,586,630 |
| `bench_search` | 40.889 / 39.277 s summed replies | 41.39 / 39.29 s | 647,439,681,116 / 647,376,736,466 |

Both step runs finished 512 games in 117,146 decisions with digest `14376018159429316568`. Search completed 40 decisions per seed with zero cap hits. The seed 1, 2 and 3 digests were `10922039126271956452`, `8584956419611041454` and `2451713630975542384`. Both runs matched the committed Engine Budget digests and each other’s full BLAKE3 score digests. Worst search replies were 0.976 and 0.958 s.

## Isolated writer attribution

`bench_isolated` drives one active native stream with both seats controlled externally, the same seeds, curated decks, random legal choices and native skipping as `bench_steps`. Its observation writer consumes the legal action count and terminal flags. All three arms reproduced the scalar step count, winner/choice digest and zero capped games.

| Writer | Benchmark elapsed | Process wall | Process CPU (user + sys) | Retired instructions |
|---|---:|---:|---:|---:|
| Strict | 2.614 s | 3.07 s | 2.46 s | 36,215,284,755 |
| Strict with an explicit frame JSON request | 3.808 s | 3.81 s | 3.43 s | 45,864,087,954 |
| Isolated | 3.126 s | 3.13 s | 3.09 s | 45,914,021,163 |

Isolation added 82,792 instructions per decision, or 26.8% over strict. The explicit-frame control reproduced 99.5% of the difference. These measurements cover the native writer only. Training also pays for encoding, policy inference and collection.

A separate 2 s, 1 ms `sample` recording of the isolated binary captured 1,657 main-thread samples. Frame construction occupied 276 samples (16.7%), including 180 under `decision_fingerprint`. Final `DecisionFrame` serialization occupied another 40 samples (2.4%). Deferring only the final string would leave the larger measured cost.

## Large boards

The existing `bench_states` vector layer invokes the isolated writer and encodes packed rows. At sizes 4, 8 and 16, mixed priority exposed 20, 36 and 68 permanents and took 27, 31 and 48 µs per vector step. The choices object checkpoint took 29, 34 and 45 µs. Crew exposed 5, 9 and 10 legal actions and took 17, 23 and 29 µs. Each timing is the median of three fixed-state samples.

| Recipes | Behavior digest | SHA-256 of deterministic work rows¹ |
|---|---|---|
| mixed, choices | `dcf29dcd98e0a37a375432ce97220db1c81a8214e6f52ee886b07da055e663db` | `d6f7462216468fc1f256ca115f379a0baeb82701041f11e9077b24181aafccd8` |
| crew-saddle | `4d9ea05bcfd6560ef0af44f8975781c6368a0fb82710772090bd01fa42216bcb` | `48a6b4c569c78192e2177afc106e5fbb0deabbd27ddcd3a1ead27236f7e11f80` |

¹ Pipe the state JSONL through `jq -cS 'select(.layer) | del(.ms)' | shasum -a 256` to compare every output and counter.

```sh
cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search --example bench_isolated
bin=managym/target/release/examples
/usr/bin/time -l "$bin/bench_steps"
/usr/bin/time -l "$bin/bench_search"
for mode in strict strict-frame isolated; do /usr/bin/time -l "$bin/bench_isolated" "$mode"; done
cargo run --release --locked --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- mixed choices --sizes 4,8,16 --layers observe,vector
cargo run --release --locked --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- crew-saddle --sizes 4,8,16 --layers observe,vector
```
