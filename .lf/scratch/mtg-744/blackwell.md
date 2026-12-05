# MTG-744 Blackwell evidence

The combined fix passed all three Scene controls with card frames disabled.
With frames enabled, the eight-head frontier and five-head grouped controls
still exceeded the 0.002 critic bound. The captured frontier replay first
diverged at the output of node encoding, even with identical printing vectors
and program states. The final float32 critic removed the largest rounding jumps
when tested individually, but the probe does not justify shipping A+B+C as the
fix for both layouts.

## Matched-weight comparison

Run `scene_blackwell/paired@609` used
`dfb732b853c36c5583c559f008584681cab6de64`, Torch `2.15.0+cu132`, CUDA
`13.2`, cuDNN `92600`, and one NVIDIA RTX PRO 6000 Blackwell Server
Edition. The base arm restored the original span preparation, scatter reduction,
and autocast critic from `5f44ebdc48`, with the default cuDNN TF32 switch
enabled. All arms used the synced MTG-698 engine and the same observation
layout within a comparison. They reused base weights from fused Adam steps
0, 1, and 3 and the same collection sampling state. Each cell covers 27
comparisons across cold, partial, and warm caches and same, five-row, and
one-row learner batches. The 16 collection rows alternate post-cast and
opening, starting at decision index 0.

Maximum absolute critic error by arm. The gate is 0.002.

| Width / heads / depth | Frames | Base | A | B | C | A+B+C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 160 / 8 / 8 | Off | 0.00781250 | 0.00781250 | 0.00781250 | 0.00211835 | 0.00056338 |
| 160 / 8 / 8 | On | 0.00390625 | 0.00390625 | 0.00390625 | 0.00195757 | **0.00252527** |
| 64 / 4 / 2 | Off | 0.00244141 | 0.00244141 | 0.00341797 | 0.00188068 | 0.00124243 |
| 64 / 4 / 2 | On | 0.00390625 | 0.00390625 | 0.00268555 | 0.00285867 | 0.00169513 |
| 160 / 5 / 8 | Off | 0.00390625 | 0.00390625 | 0.00195312 | 0.00265896 | 0.00177121 |
| 160 / 5 / 8 | On | 0.01562500 | 0.01562500 | 0.00390625 | 0.00295687 | **0.00317407** |

The largest legal log-probability error across all arms was 0.000107944.
The combined arm's maximum repeated-forward error at fixed weights was zero
for legal log-probabilities and 0.000000477 for values. The base arm repeated
value drift reached 0.015625. [Maxima with decision indices, stages,
and weight digests](blackwell-maxima.tsv).

The captured base frontier comparison with frames disabled had partial-cache
value 0.12255859 vs 0.11914062 on opening decision 1 at step 0. Its largest
error was 0.0078125 on post-cast decision 8 at step 3. In the combined arm with
frames enabled, post-cast decision 8 at step 0 scored -0.33856851 in the
16-row collection batch and -0.33604324 in the five-row learner batch
`[13, 3, 8, 1, 15]`. Its node encoding differed by 0.01296616 after fixing
printings and then full program states. Both the node encoding and the
critic matched bit-for-bit when the replay also held the prepared batch
identical. The probe locates the first observed difference at node encoding.
It leaves the specific operation inside that function and the grouped
control's residual failure unattributed.

## Paired timing

Six timed pairs alternated execution order after a warmup pair. A Scene
pair scored 257 collection decisions and 256 learner decisions per arm
using fixed native rows with frames disabled. Each 64-row batch contained
1,056 nodes and 192 edges. Learning included host preparation, forward,
backward, and four fused Adam steps. The v11 control ran forward/backward
through 128 real card programs with 19,152 tokens ten times per arm. Times
are synchronized wall time and memory is peak CUDA allocation.

| Phase | First pair ms, base / combined | Median ms, base / combined | Paired median change | Paired range | Peak MiB, base / combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frontier collection | 107.152 / 103.370 | 103.298 / 102.902 | -0.39% | -0.91% to +0.30% | 69.404 / 69.403 |
| Frontier learning | 226.928 / 222.896 | 215.237 / 213.955 | -0.66% | -1.43% to +0.26% | 220.543 / 220.195 |
| Small collection | 62.977 / 60.282 | 60.112 / 60.242 | +0.13% | -0.07% to +0.87% | 36.041 / 36.040 |
| Small learning | 106.273 / 102.640 | 101.687 / 102.404 | +0.65% | +0.40% to +1.75% | 50.534 / 50.431 |
| v11 packed GRU forward/backward | 93.462 / 82.225 | 81.573 / 79.750 | -2.17% | -4.54% to -0.66% | 138.481 / 138.481 |

Frontier and small collection spreads cross zero. The small learner phase
was slower in all six pairs. The v11 packed-GRU phase was faster in all six.
These are phase measurements on fixed inputs. The first pair ran after the
parity probe had already initialized CUDA, and full-game throughput remains
unmeasured.

## Receipts

Etude confirmed deletion of `bench-rp-pro6000-3e54cba52ea8` at
2026-12-05 02:16:14 UTC. The launcher listed an estimated $0.17 for the
machine and $0.16 against the experiment's $1.00 ceiling. The machine's
admitted maximum was $0.92356667 at $2.69/hour. A settled provider bill was
still unavailable at closeout. There were no other MTG-744 rentals.

The full output and three captures are retained in the Etude run's `out/`
on the `r2` storage. Fetch by output filename using the Pass 2 launcher at
`.runs/mtg744/launcher`. Each capture contains the packed native tables,
weight tensors, layout indices, and both sets of scores.

| Output | SHA-256 |
| --- | --- |
| `scene-blackwell.json` | `a977642dc50fc1469cc9e701e2104538ce2112c85e281017f2d2fc08f9c15361` |
| `frontier-frames-0-base.pt` | `6f6ce96516fe9d9547161913ad6ac40fd1106d9e64aa13cacb3cecbebc433e28` |
| `frontier-frames-1-base.pt` | `b12633555219efce61ed008f3dedbf869deb3290a7a4707f1bfa7cf7e50409cd` |
| `frontier-frames-1-ABC.pt` | `43b33ec3aab977542a9aa2de6ebbd594c2c175f95055d4c01dcb24396c67ad0c` |

Pass start was `1cbca20804bfb79f344a34aa93d69f5e1c1e1f8a`.
`scripts/verify_plan.py run` selected no package checks for the scratch-only
diff. The direct CPU probe smoke passed in 10.37 s. The synced CPU parity
gate passed for both frame layouts in 19.60 s. Package boundaries recorded
51 passes and one skip in 39.20 s, and the public API check passed.

## Node column attribution

Run `scene_node_precision/paired@609` used `d980c3dd40e382d45f5f4b4362720cce75ec569a`,
the same Blackwell GPU model, and the same Torch, CUDA, and cuDNN versions.
The replay used the saved native tables. Removing the `finish ability` token
introduced at sync restored the historical word order. Each intervention
substituted the collection output for the aligned rows of one learner operation, then
rescored the entire decision. Both replays used post-cast decision 8 in the
cold 16-row collection batch versus learner rows `[13, 3, 8, 1, 15]`.

| Stream substituted | Frontier stream error | Frontier critic error | Grouped stream error | Grouped critic error |
| --- | ---: | ---: | ---: | ---: |
| None | — | 0.00252527 | — | 0.00159788 |
| Player columns, first linear | 0 | 0.00252527 | 0.00195313 | 0.00000668 |
| Object columns, first linear | 0.00195313 | 0 | 0.00390625 | 0.00012445 |
| Object columns, second linear | 0.00097656 | 0 | 0.00195313 | 0.00012445 |
| Column norm | 0.01296616 | 0 | 0.01709342 | 0.00000024 |
| Printed norm | 0 | 0.00252527 | 0 | 0.00159788 |
| Text norm | 0 | 0.00252527 | 0 | 0.00159788 |

The frontier weights at step 0 matched the Pass 2 digest
`42d62dae5b70a05f1f4148529377458eeedfb237d9477aaf65b2c85aca42dc1e`.
The aligned inputs matched and the object projection's first linear was the
earliest differing operation. Substituting that output reduced legal log-prob
error from 0.00003052 to zero. The grouped replay performed one fused Adam
step and produced `8584d86815b1f00c8889eaa03a40974313de702a8781f7ced2ec0599568cb043`,
while Pass 2 recorded `9211fbbda2082bac3c44cda53a4c3c98514eb7fc95253624307789d4b5fd58ce`.
Its error was already within tolerance. Its substitutions show projection
sensitivity in player and object columns. The original grouped 0.00317407
remains unattributed. The probe required both original failures to reproduce
before proceeding to the precision candidate, CUDA gates, and paired timing,
so this allocation measured attribution only.

Etude confirmed deletion of `bench-rp-pro6000-39e825a1dae4` at
2026-12-05 02:53:16 UTC. It recorded about USD 0.16 against a USD 0.50
experiment limit, with a machine cap of USD 0.46626667 at USD 2.69/hour.
Provider settlement is pending. The full `scene-attribution.json` is in
this run's `out/` with SHA-256
`9451717609f42b62212450ac44b71603424499a5b823ebe7c440615fdcae2569`.
