# Where should the Transformer Scene spend its capacity?

This exploratory screen asks whether a deeper card-program encoder, more board
layers, or a wider board model buys playing strength faster than the standing
v11 `tla-v3` w384l8 recipe. The prediction is that the w256l8-p4 Scene will
lead the equal-active-time screen and finish at least 52% head-to-head against
v11 on held-out TLA. An equal-time result below 50% against v11 or a different
Scene leading the screen would count against that prediction. All seven arms
start from seed 40902 on the same closed-decklist TLA trophy population. One
training seed and potentially unequal GPU co-tenancy limit what the comparison
can establish. The opening cap was USD 20 including scoring.

## Design

All Scene arms use the rotary Transformer with card frames off, the
[encoder study's](tla_scene_encoder_2x2.md) selected configuration. Only the two
within-width p2/p6 pairs isolate program depth. The other arms compare whole
allocations.

| Arm | Board width | Board heads | Board depth | Program depth | Board FFN |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scene-w160l8-p2` | 160 | 5 | 8 | 2 | 800 |
| `scene-w160l8-p6` | 160 | 5 | 8 | 6 | 800 |
| `scene-w160l12-p4` | 160 | 5 | 12 | 4 | 800 |
| `scene-w256l8-p4` | 256 | 4 | 8 | 4 | 1,024 |
| `scene-w384l8-p2-m4` | 384 | 6 | 8 | 2 | 1,536 |
| `scene-w384l8-p6-m4` | 384 | 6 | 8 | 6 | 1,536 |
| `v11-w384l8-control` | 384 | 6 | 8 | — | 1,536 |

All arms use the standing LARGE learning schedule (4,000 updates, 10,000
reference steps) and 256 rollout streams. The December 6 u800 rerun saves a
raw policy every 100 updates and keeps all seven allocations through the
11.5-hour training window. Launch the seven slots together on one shared
RunPod Blackwell to get grouped attempt deadlines. The USD 4.62 per-arm cap
includes 15 minutes for startup and covers all attempts. The USD 32.34 total
training cap and USD 9.16 already committed at preflight leave about USD 8.50
of the approved USD 50 study ceiling for scoring. Check actual attempt
deadlines after admission, and placement and co-tenancy before comparing
timings. Earlier cohorts retain the caps recorded with their launches below.

The primary screen uses the latest trained checkpoint at or below the
shortest available active training time. It pairs every arm against native-v4,
each Scene against v11, and every pair of Scenes on 64 certified held-out TLA
deals. The equal-update comparison uses the highest positive update common to
the selected roster. By default all seven arms must supply trained checkpoints.
Use the `runs` map in the scoring selection to pin exact Etude run addresses
when retrying an arm or deliberately scoring fewer arms. Partial tournaments
are labeled `partial` and tag the omitted arms without changing shared match
keys. A 32-deal trajectory against native-v4 covers u100 through u800 at
100-update intervals where all selected arms delivered the milestone. FDN
transfer uses the TLA equal-time checkpoints for two or three Scene finalists
and v11 on 64 frozen FDN deals. After the primary readout, keep the same roster
and pin every roster member's checkpoint hash, the Scene finalists, and the
selection rationale. Etude 0.5.3 reserves the sum of compatible evaluation jobs,
so declare one stage per quote. `tla_scene_allocation_scoring.json` pins the seven
u800 run addresses, leaving the earlier learners out of every stage. Change
`stage` to `equal-update`, `trajectory-native` or `fdn-top`, retaining `runs`. For FDN,
add `finalists`, `checkpoints` and `rationale`. Stage changes leave the TLA
environment identity stable. All scoring uses CUDA BF16 and four replay-verified
legs per scored deal.

On December 6, before any matches played, scoring moved to `rp-l40s-s6`.
Etude sizes the CUDA worker pool from host resources, with up to four workers
on this 12-vCPU template. Each stage defaults to 2 hours and a USD 3.40 cap
including startup. Override `max_hours` and `max_usd` only if the selected
stage needs different limits and fits the remaining study budget.

Once the seven pinned runs have ended and delivered trained milestones, quote
the selected stage from the scorer on the `90b35f24ddd8` training engine.
Apply the scoring declaration changes there before the first match. Check
the rebuilt engine's card digest against the checkpoint receipts, then hold
that scoring source fixed across TLA stages. The launcher skips
already-admitted training runs.

```sh
uv run --extra artifacts --extra evaluation --with etude-sdk==0.5.3 etude launch \
  experiments/tla_scene_allocation.py --quote \
  --rent rp-l40s-s6 --source r2://manabot/jobs/tla_scene_allocation
```

## Local gate and launch status

On 2026-12-05, the reduced Etude CPU smoke used the w384l8-p6-m4 policy
with two streams, one transition and 16-row forwards. It exported and reopened
both raw checkpoints and resumed the saved learner and collector from u1 to
u2. Four complete games replayed without mismatch across 607 decisions.
Four empty interrupted prefixes also replayed and are not complete games.

| Checkpoint | Cumulative active training | CPU attempt wall time | Peak RSS | Raw SHA-256 |
| --- | ---: | ---: | ---: | --- |
| u1 | 66.736 s | 78.18 s | 8.23 GiB | `a879a864c657cf0fe960c932513345f8f8e7823bbf8074560a93de1a7a50f683` |
| u2 | 84.280 s | 27.68 s | 3.99 GiB | `5303b0d63dfde938d9e7fbc018a117679e450e6653998b79244a754388268ec9` |

At 20:24–20:27 UTC the named G4 lease still ran through 13:43 UTC on
December 6, but all eight slots were occupied. The dry quote for 13 hours
per arm returned “at its machine limit” and supplied no price. The launcher
confirmed the USD 20 stored limit and USD 0 committed. No cohort was queued.
CUDA parity, warm GPU timings, paid checkpoint digests, and strength results
are unavailable.

At 20:49 UTC a fresh quote placed all seven jobs on the same already rented
G4, `colab-g4-s8-5424c0e0f69b`, alongside one evaluation. Its lease ran through
12:52 UTC on December 6. The window was reduced to 11.9 hours per arm to
reserve 30 minutes for startup and 3.5 hours for scoring. Etude quoted
USD 11.92 for the first wave (about USD 1.70 per arm) against the USD 15.96
training reservation and USD 20 study ceiling. The quote did not rent another
machine.

The first submission (`64a6d8e89987`) expired during Git source preparation
without starting a job or incurring spend. On retry, Etude verified a shared
source receipt for the identical seven revisions before opening the
reservation. The refreshed quote was USD 11.83 at 11.8 hours per arm.
Etude admitted all seven `@40902` runs at `d753675b26cf` and recorded USD 15.96
committed under the USD 20 ceiling. This was a reservation, not settled spend.

Actual placement differed from the quote. The w160l8 p2/p6 pair landed on
`colab-g4-s8-1fbbb017ce74`. The w160l12, w256l8, w384l8 p2/p6, and v11
arms landed on `colab-g4-s8-5424c0e0f69b`. The two isolated program-depth pairs
remain same-host. Compare warm timing only with the observed occupancy in
view, and report the cross-host equal-time contrasts as exploratory. At
21:02 UTC Etude listed the two w160l8 arms in setup and the other five as
running. That snapshot did not establish which gates passed.

### CUDA BF16 setup results

The retained setup logs for `d753675b26cf` show four passes and three
failures on RTX PRO 6000 Blackwell (compute capability 12.0). Each Scene
arm matched exactly on the full 16-row batch before Adam, including with
cold, partial, and warm printing caches. The first five-row comparison
failed for three arms, all at learner row 2 (retained row 8, after casting
Opt). The failing critic errors exceeded the declared `2e-3` absolute
tolerance, while legal log-probabilities stayed well inside it. Those
three jobs stopped in setup, before the optimizer or training ran.

| Arm | Gate | Max legal log-probability error logged | Max critic error logged |
| --- | --- | ---: | ---: |
| `scene-w160l8-p2` | Pass | `3.56436e-5` | `4.87804e-4` |
| `scene-w160l8-p6` | Fail before Adam | `3.05772e-5` | `2.70115e-3` |
| `scene-w160l12-p4` | Pass | `4.07696e-5` | `1.75500e-3` |
| `scene-w256l8-p4` | Fail before Adam | `1.53184e-5` | `2.77042e-3` |
| `scene-w384l8-p2-m4` | Pass | `1.02758e-4` | `5.98431e-4` |
| `scene-w384l8-p6-m4` | Fail before Adam | `2.93255e-5` | `2.28959e-3` |
| `v11-w384l8-control` | Pass on two standing-recipe rows | — | — |

All failures appeared with cold collection. That rules out needing a
partially warmed cache to reproduce the error, but does not distinguish
regrouped program encoding from board or critic arithmetic. The earlier
[L4 critic investigation](tla_scene_throughput.md) is a lead, not an
attribution for these Blackwell Transformer runs.

The first checkpoint listing after setup showed only u0 for the four
training arms and none for the three failed arms. Etude reported approximately
USD 9.19 committed of USD 20 after the failures, not settled spend. No
replacement was submitted and no scoring was launched. The frozen cohort
cannot supply a seven-arm common update or either isolated p2/p6 contrast.
A later readout from the surviving jobs would be a partial screen and could
not select finalists for the original six-allocation comparison. There are
no strength results yet.

### CPU repair and scoring decision

On CPU, replaying the same post-Adam critic activation through the final
linear projection at 16 and five rows reproduced the `1.4305115e-6` error at
retained row 15. The inputs to the final projection were identical. Reducing
the dot product along features instead of dispatching a matrix multiply
removed the fixed-input discrepancy. The projection still loads the same
weight and bias keys and backpropagates through both. The two original
head-64 CPU gate cases pass at the unchanged `1e-6` tolerance, with gradients
enabled for the regrouped learner batch.

This does not attribute the paid Blackwell failure: it was at retained row 8
before Adam. Etude accepted the separate `blackwell-parity` declaration from
`162c1b95c7` offline, with a 15-minute slot and USD 0.50 job cap. Quoting
against the shared G4 required SSH to the Etude launcher, which timed out.
No probe or replacement was submitted, no new rental was started, and the
repair has no Blackwell timing, parity, or checkpoint receipt.

The stored u0 policy headers confirm all four survivors ran on paid source
`d753675b26cf` with card digest `4b96470d1c48…`. The repaired checkout,
including its rebuilt extension, reports `bd2b23f54d4c…`. The paid Scene
writer vocabularies also differ. The learner-state headers give these
training-input digest prefixes:

| Surviving Scene | Paid source | Repaired checkout |
| --- | --- | --- |
| w160l8-p2 | `5d1a621f43f6` | `c28df2058c95` |
| w160l12-p4 | `6de237266db4` | `2135bd8fe174` |
| w384l8-p2-m4 | `dcc5ac41eb2cb` | `de6e72fdd143` |

Choose the partial screen of those three Scene arms and the original v11
control, evaluated on the paid engine. A repaired-current-source retry would
change the training environment as well as the allocation. The partial
primary has 10 pairings instead of 28 and cannot test the predicted w256l8-p4
lead or either isolated p2/p6 contrast. At the 21:29 UTC storage read the four
arms still had only u0 raw milestones. No strength ranking, FDN finalist
selection or u4000 recommendation is available yet.

### Paid scorer verification and checkpoint availability

Both archived callbacks ran locally with a native extension rebuilt from
`d753675b26cf`. With the staged corpora, the setup check matched the
paid card digest, the native-v4 source digest and the TLA (`a4b83e7a12b4…`)
and FDN (`a026d5eeadb96…`) scorer file digests. The callbacks admitted all 64
TLA and 64 FDN deal definitions and resolved four legs, BF16, a 300-second
limit and two replay workers. This checked pairings without playing games.
The first paid evaluation worker must pass the same identity check in setup.

At 22:39 UTC on December 5, the experiment store had delivered a positive
raw milestone only for v11. Its u100 checkpoint used 2,070.23 active training
seconds and has SHA-256
`25ddd4658373633c7fc13c89d8f77b63bfba304e4c392e8dd35ff009fd75c49b`.
The three Scene runs still had only u0. Their last delivered game-journal
markers showed u78 (w160l8-p2), u87 (w160l12-p4) and u86 (w384l8-p2-m4).
Those markers are progress, not closure receipts. `etude status` timed out
connecting to the selected launcher on `mini-heart`, so live state, lease
closure and cost settlement could not be confirmed. No scoring or replacement
was submitted. The prediction, rankings and recommendation remain unread.

### Replacement after the launcher outage

On December 6 at 01:16 UTC, Etude confirmed that the four original survivors
had all closed with `machine_lost` at u79, u88, u87 and u108, each after its
only attempt. Only v11 delivered a trained policy, so the planned four-arm
readout cannot run. Etude listed about USD 3.81 committed against the stored
USD 20 limit. The seven fresh `-critic-fix@40902` learners keep their original
seed and use the repaired card world. Their addresses do not resume or
overwrite the original runs.

The original replacement plan reserved USD 0.50 for a standalone Blackwell
probe. The replacement now uses only the unchanged per-arm CUDA BF16 setup
gates. At the reported USD 3.81 already committed, seven USD 1.65 job caps
leave USD 4.64 of the USD 20 ceiling for scoring.

Etude confirmed deletion of the two original G4 leases. The newer G4
allocations stayed in startup or ended unavailable. The probe and 10-hour
cohort dry quotes both proposed a new rental with no observed CU rate, so
neither proved placement on an existing host or a price within the cap.
Provider availability showed one of two leases in use and another rentable,
which did not indicate a ready worker. No probe or replacement was submitted.

### RunPod Blackwell placement

On December 6 at 05:17 UTC, after the second Colab G4 assignment failed with
HTTP 503, the approved `rp-pro6000-s8` template offered an RTX PRO 6000 Blackwell
at USD 2.69/hour. The provider reported 0 of 1 machines in use. Eight slots on
a new host did not mean an existing shared slot was free. At that rate, a solo
15-minute probe plus Etude's 15-minute RunPod startup reserve costs USD 1.345,
above the USD 0.50 probe cap. Etude 0.5.3's placement calculator rejected that
configuration and priced seven co-located 3.9-hour training slots at USD 11.16
including startup. The latter is a dry calculation from the provider offer,
not an admission. The one ready Colab G4 was full. The study still has no
post-repair CUDA parity result or replacement training admission.

On December 6 at 06:07 UTC, the live launcher quote selected exactly the
seven `-critic-fix@40902` arms for a single new `rp-pro6000-s8` host. It
quoted USD 2.69/hour, USD 1.59 per arm rounded and USD 11.16 total, including
startup. The declared cap is USD 11.55. Each arm must pass its unchanged
fixed-weight CUDA BF16 gate before it starts training. If scoring later uses
`mini-r2`, keep one checkpoint per evaluation job.

```sh
PYTHONPATH="$PWD" uv run --extra artifacts --extra evaluation --with etude-sdk==0.5.3 etude launch \
  experiments/tla_scene_allocation.py --quote --training-hours 3.9 \
  --revision efec347c4326204240a71abeb5a6e2451c3ef6a6 \
  --rent rp-pro6000-s8 --source r2://manabot/jobs/tla_scene_allocation
```

The first queue preparation expired before admission because Etude fetched
the same origin history separately for each arm. It acquired no rental.
The retry verified the published revision once, shared that receipt across
all seven requests, and queued all seven at 06:18 UTC. Etude retained source
`efec347c4326` for every address and reported about USD 15.36 committed
against the USD 20 study ceiling. Queue admission alone does not establish
placement, CUDA parity, or training progress.

At 06:19:36 UTC the launcher confirmed `rp-pro6000-s8-963915a63b69`.
All seven landed on that Blackwell and entered setup on attempt 1 of 4.
Etude listed the rental deadline as 10:28 UTC, but all seven worker logs
recorded a 06:57 UTC attempt deadline. In Etude 0.5.3, the quote and immediate
`launch` use grouped cost shares. The asynchronous `queue` scheduler prices
each attempt as if it occupied the GPU alone. At USD 1.65 and USD 2.69/hour,
that bound is 36.8 minutes including setup. The actual first attempt needs
under 2.76 seconds per update to reach u800 even before setup, versus 17.55
seconds for the quoted 3.9-hour window. A higher study ceiling would not
change the active workers' deadlines. For a future paid attempt, verify a
grouped launch's actual deadlines, then use observed warm steps to size it.
No cap was raised.

### Replacement CUDA BF16 gate

On the same Blackwell (capability 12.0), six arms passed setup and reached u1
or later. At 06:27 UTC the launcher listed those six between u1 and u3 with
about USD 13.76 committed study-wide after the failed arm closed. This is
not a final bill or a warm throughput measurement. All three of the
original setup failures passed this time.
`scene-w384l8-p2-m4-critic-fix@40902` failed before Adam and did not train.
The Scene gate still requires absolute error at most `2e-3`. The v11 control
passed its two-row collection-to-learner check.

| Scene arm | Setup | Max legal log-probability error logged | Max critic error logged | Reopened fixture SHA-256 prefix |
| --- | --- | ---: | ---: | --- |
| w160l8-p2 | Pass | 0 | `3.54350e-4` | `a6048a67ee9b` |
| w160l8-p6 | Pass | `4.07696e-5` | `8.87036e-4` | `1bcc7c78df04` |
| w160l12-p4 | Pass | `2.41995e-5` | `1.39141e-3` | `52cfd02bc69a` |
| w256l8-p4 | Pass | `2.03848e-5` | `7.96705e-4` | `289e5d588158` |
| w384l8-p2-m4 | Fail before Adam | `4.08888e-5` | `4.36437e-3` | — |
| w384l8-p6-m4 | Pass | `3.05176e-5` | `1.39752e-3` | `e42540c2c368` |

For the failing arm, the full batch agreed exactly before Adam in all three
cache states. In the five-row learner batch, four values missed tolerance.
The largest error was at subset row 0, retained row 13. The critic's MLP
input changed by up to `8.76488e-3`, its final projection input by
`7.30896e-3`. Freezing the printing vectors changed neither error. The
fixed-input scalar GEMM discrepancy was zero. This failure is upstream of
the scalar projection and remains with printing vectors held fixed. The
earlier CPU repair does not explain it, and the different catalog and
failing row prevent attributing the original Blackwell failures from this
receipt.

The primary seven-arm screen and both complete-roster endpoints remain
unavailable without a trained milestone for w384l8-p2-m4. Let the six
passing learners keep whatever trained milestones they deliver. Do not
substitute the older cohort or present this batch as a complete allocation
comparison. No TLA or FDN scoring has run.

### Candidate u400 cohort

The 06:57 UTC deadline was for individual attempts, not the cohort. At the
first post-deadline read, all six passing jobs remained active, having reported
u52, u47, u44, u43, u21 and u54 in arm order with w384l8-p2-m4 omitted. The
w384l8-p6-m4 and v11 jobs had entered attempt two. The v11 worker log showed
a new 07:25:39 UTC deadline. R2 showed only u0 raw policies for the seven
replacement addresses. The old Colab v11 u100 was still present and belongs
to a different source. Etude reported about USD 13.95 committed, not a final
bill, and the existing Blackwell had not been deleted.
At 07:00 UTC all six passing jobs were on attempt two and R2 still had no
positive raw milestone for this cohort.

The candidate gate retains `2e-3` for CUDA BF16 log-probabilities and
same-grouping critic agreement. Only the regrouped BF16 critic has a `1e-2`
bound. The gate uses the same rule for v11. When available, a float32
forward at the same weights measures drift for both groupings. If the
reference fails, the gate logs the error and still checks BF16 parity.
The CPU float32 limit is unchanged. This bound
rejects swapped critic rows in the local test. No paid Blackwell job has used
the new bound.

The new declaration uses `launch` for a single seven-arm group. Its slot
caps include 15 minutes of startup at a USD 2.75/hour planning rate, so a
shorter `--training-hours` also lowers the reservation. The u400 target does
not guarantee that every arm gets there. A three-hour
`launch --quote` returned `job dollars do not cover the hours` while the
old cohort was active. No new jobs were submitted. Read the final milestones
and settled bill before re-quoting against the USD 20 ceiling and USD 4
scoring reserve. A paid launch also needs approval of the new critic bound.

### Grouped u800 launch

On December 6 the study ceiling rose to USD 50 and the regrouped-critic
gate was approved without changing the other checks. The seven `-u800@40902`
runs use `90b35f24ddd8` with no pruning at u100. The grouped dry quote was
USD 31.61 at USD 2.69/hour. At 17:29 UTC Etude admitted `4b5fd94be441` and
placed every arm on `rp-pro6000-s8-975f9fb2dd91`. All seven first attempts
were recorded at 41,400 seconds (11.5 hours). Their setup logs confirmed
that the worker deadlines span 04:59:15–04:59:33 UTC on December 7, ahead
of the rental deadline at 05:13:56 UTC. `limits` recorded USD 41.50 committed,
including USD 32.34 in flight, leaving about USD 8.50. This is admission
and deadline evidence, not a final cost receipt.

By 17:36:46 UTC all seven worker logs had moved from setup to training on
attempt one, confirming that the approved CUDA BF16 gate passed for each
arm, including w384l8-p2-m4. The worker's independent rental timer was
active. The launcher's background heartbeat was stale during this check,
so the worker logs in R2 are the source for these startup receipts.

The setup logs separate the collection–learner critic error from the distance
between the BF16 learner and a float32 learner. Each number below is a maximum
absolute error in units of 0.001. Scene rows include the checks before and
after one fused Adam step. The v11 setup checks fixed weights only.

| Arm | Collection–learner full | Collection–learner regrouped | BF16–float32 full | BF16–float32 regrouped |
| --- | ---: | ---: | ---: | ---: |
| w160l8-p2 | <0.001 | 0.901 | 3.402 | 2.501 |
| w160l8-p6 | <0.001 | 0.366 | 2.119 | 2.120 |
| w160l12-p4 | 0.252 | 0.544 | 2.210 | 1.972 |
| w256l8-p4 | <0.001 | 0.141 | 0.450 | 0.504 |
| w384l8-p2-m4 | <0.001 | 0.776 | 2.159 | 2.935 |
| w384l8-p6-m4 | <0.001 | 2.012 | 3.085 | 1.556 |
| v11 | 0 | 1.953 | 0.474 | 2.295 |

The largest legal log-probability error was 0.000041. The deepest w384
program encoder would have narrowly failed the old 0.002 regrouped critic
bound, while its full-batch parity stayed below 0.000001. These checks
qualify the setup and do not measure playing strength.

At 17:55–17:57 UTC all seven runs were still on attempt one. R2 had delivered
one raw u0 checkpoint per arm and no positive milestones. The rental was
still available and the launcher reported USD 41.50 committed. No scoring was
quoted or launched on the opening checkpoints.

The L40S scorer was prepared at `6459d04397fe`, directly on the paid training
revision. The rebuilt engine reported card digest
`006da5ed651060e23b192f620da0c6d09e9d6d61cb9bca47c5ea38f36edfc556`,
matching the R2 checkpoint bindings. The real w160l8-p2 and v11 u0 raw
checkpoints matched their recorded digests (`895c3fad2f0c…` and
`376633cbf796…`) and reopened through the CPU policy loader. All 64 TLA
and 64 FDN pairing definitions resolved on that build, and both policy
families passed admission on the first deal of each arena. This preflight
played no games and does not make u0 eligible for any readout.

The six earlier `-critic-fix` learners that passed setup all delivered raw
u100 policies from `efec347c4326`. Only v11 also delivered u200. These are
eligible for a separate u100-vs-native-v4 readout, not for the u800 roster.
Etude confirmed the earlier rental was deleted at 08:22 UTC and billed
USD 5.4372.

| u100 arm | Active training seconds | Raw SHA-256 prefix |
| --- | ---: | --- |
| w160l8-p2 | 3,805.45 | `251a3d6dbefe` |
| w160l8-p6 | 4,475.01 | `0ffc3618c31b` |
| w160l12-p4 | 4,409.79 | `4cb8af899417` |
| w256l8-p4 | 4,624.64 | `b06e35040bb1` |
| w384l8-p6-m4 | 5,168.01 | `00fd081e5ed5` |
| v11 | 2,731.40 | `11787023e371` |

The archived evaluation callback pins CUDA BF16, so `mini-r2` needs a
separate scorer on the archived card world with a supported device and
precision. Use one checkpoint per EvalJob and a distinct scoring identity.
