# TLA Rotisserie: game rewards versus opening values (MTG-370)

## Problem and outcome

Compare learning public drafting and deck construction from completed-game
rewards with learning from a frozen game player's opening critic. Neither arm
uses human drafts, imitation weights, or a human-policy KL anchor. The result
is an exploratory feasibility comparison, including negative or incomplete
results, rather than a replicated strength claim.

Jack Heart, 2026-11-14: "Then the second thing would be, let's say that we set
up a world where it's like 4 copies of every common, 2 copies of every uncommon,
1 copy of every rare and mythic. Just skip the bonus sheet cards and then we
set up a rotisserie draft world and we do self-play there. Again we have the
question about whether to train against game rewards or the value function.
In this case we might expect the value function for decks to be a little
weirder because these are going to be decks that the pilot was not trained on
but I think we could still do the experiment."

TLA is the initial-set assumption in the Task brief. Select eight seats, 45
picks per seat, public snake rounds (0..7, 7..0, repeat), one shared supply,
and free ordinary basics during construction. Both endpoint seats therefore
pick twice consecutively between rounds. Rotate policy assignments across
these positions. Each seat constructs exactly 40 cards by 40 successive legal
additions; this is an episode cap, not a change to Limited's minimum or general
deck legality. Unused drafted cards become its sideboard. No sideboarding
between games in this first comparison.

This serves the experiments Wave's reproducible-checkpoint and full-game
measurement goals. A one-seed feasibility run satisfies neither the replicated
improvement KR nor the human-challenge KR.

## Current implementation and remaining work

Iteration feedback, 2026-11-14 (Graph direction, author unspecified):
"The implementation nevertheless can make independent progress: implement the
accepted draft Prepared/policy/learner/executor integration and supervised
reward and failure-accounting paths using controlled fixtures, then verify
gradient ownership and fixed-reference evaluation plumbing. Do not bypass
checkpoint admission or claim a measured comparison; a compatible competent
player and critic remain necessary for the reward run."

Slices 1–3 are implemented. Shared Prepared has explicit game and draft cases;
the draft policy, seat-owned terminal-return update and `TrainRotisserie`
operation use the maintained Learner/executor. Opening scoring uses the same
supervised child as complete games and stops before the evaluated seat acts.
The error ledger distinguishes successful opening observations from completed
games; failed/incomplete bundles cannot learn. Fixed earlier-reference tables
cross draft/game seats and retain opening/outcome divergence and missing slots.

Remaining: gate/review, then a competent compatible world-bound player and
critic admitted through the supported loader. The previously retained frontier
refusal remains the concrete experiment dependency. No measured comparison,
strength claim, replacement player, checkpoint shim, paid launch or landing.
The public script exposes `compare` and `compare --fixtures`; fixtures are
software validation only. The standalone proof uses a two-seat/one-pick fixture,
not the measured eight-seat schedule. No automatic experiment resume is claimed.

## Findings and constraints

Base is `73fce0f56306021b9c87e8a123b48f391d375e06` (origin/main had no
commits beyond HEAD at the third realign, 2026-11-14). The references supplied under `scratch/mtg349-reference/`
are background, not implementation to import. Jack Heart's relayed direction
in comment e5cef2e5-8531-47f5-b51a-d8072fe7b36a, 2026-11-14:
"Read it as background only; do not duplicate the prototype trainer or adopt
its experimental checkpoint bypass as production compatibility. Both MTG-349
random-start arms are live on the mini with two workers each; leave them and
the earlier evaluators running."

### Printing membership, rather than first-printing files

The 2026-11-14 Scryfall probe joined all 278 `tla.*` definition IDs to their
actual printings: 89 common, 109 uncommon, 60 rare, 20 mythic, hence 654
nonbasic copies. That is **not the complete TLA supply**. A paginated
`set:tla -type:basic`, `unique=cards` query found 281 nonbasic identities.
The other three are already defined under their first printing:

| Definition | TLA printing ID | TLA rarity |
| --- | --- | --- |
| `ptk.corrupt_court_official` | `4692610e-d64c-438e-b5ad-0cf67fd57f1f` | common |
| `eld.epic_downfall` | `3b4a6804-04f5-4467-bb1c-9466a47bc55f` | uncommon |
| `ths.lightning_strike` | `5787b0e0-9469-4a6d-8b81-c992628e28c0` | common |

Separate API reads confirmed matching Oracle IDs between each authored
first-printing ID and its TLA printing. Correct totals are **91 common, 110
uncommon, 60 rare, 20 mythic: 664 copies**, with 304 left after 360 draft picks.
All 281 nonbasic identities have authored definitions; do not duplicate those
three card functions or exclude them because their keys are not `tla.*`.

The kickoff probe is `scratch/tla-printing-probe.json`, SHA256
`358e1af6f097b4b3732c60cbe1f0118074028f586e3e3969c6fca7ca02efc6b4`
(present at realign with that digest; implementation did not find it). A fresh paginated search and exact-ID
collection join recreated the inventory in `managym/src/cards/printings/tla.json`,
including retrieval provenance and both printing identities. Requests used
`https://api.scryfall.com/cards/collection` and exact-ID card endpoints, followed
by the set search; retain checked printing identity, rarity, membership and
retrieval provenance when promoting it. Scryfall's own
[card field types](https://github.com/scryfall/api-types/blob/main/src/objects/Card/CardFields.ts)
separate printing ID, Oracle identity, set and rarity. No runtime network fetch.

`managym/src/world.rs::set_cards` currently filters definition-key prefixes.
That differs from printing membership. Add an explicit printing-aware selection
to this native set owner, exposed as `managym.set_cards(..., printings=True)`;
preserve existing calls' first-printing semantics. A native printing table
joins a stable definition key to the selected set printing ID and rarity;
never overwrite `CardDefinition.scryfall_id`, which identifies its first printing.
Keep this bibliographic data outside `PrintedCharacteristics` and out of game
learning tokens. Supply counts derive from this table once, natively. Missing,
ambiguous or contradictory metadata stops preparation with named rows; no
rarity guessing, bonus-sheet fallback or partial-set execution.

### Existing construction authority

`managym/src/format/limited.rs` already owns `CardPool`, `Limited::available`,
`Limited::legal`, `Limited::issues`, and `LimitedBuild`. Count rows use the
full catalog's CardDefId axis, not only the selected set. Basics are identified
from printed characteristics and may fill remaining construction slots even
when absent from a pool. Python batch bindings live in
`managym/src/python/deck_bindings.rs`. Their caller contract is covered by
`tests/training/test_deck_building_foundations.py`.

`manabot/pools.py::PoolCorpus` requires human-build provenance and a frozen
trophy split. It is the wrong record for generated draft episodes. Keep it
unchanged; use native `CardPool` plus a new typed draft transcript.

### Frozen-player admission is a real dependency

The Task's reference is frontier Small `final.pt`, expected SHA256
`c95c61aa298528e5c2782430d5e3f90929d3e9b7ac8b1fc45f560ed6ab4bbaf8`.
No compatible current-source player has been established. On 2026-11-14,
the maintained loader on MTG-349 source `a289fe066b9128639238574c8b83f6da528aa8df`
refused `probe/data/final.pt` with:
"checkpoint world/setup/input binding differs from this runtime in
naming_vocabulary, world_digest; it records no source revision".
This was a read-only admission probe, not a game or an evaluation. After the
local native rebuild, current-source admission also refused the same checkpoint;
the retained receipt is `.runs/tla-rotisserie-player-admission-final.json`.
The earlier cancelled import probe did not establish admission either way.

`backends/torch/checkpoint.py::load_checkpoint` calls
`model/world.py::validate_checkpoint_world` before state loading. The copied
`adopt_pilot.py::adopt` explicitly bypasses this boundary and initializes
unmatched vocabulary rows. Do not use or generalize it here. MTG-353 owns
general compatibility. The reward run requires either its supported admitted
artifact, or an already compatible competent checkpoint with retained identity
and evidence. A random policy/heuristic can validate plumbing, never substitute
for the requested competent frozen player or opening critic. If unavailable,
finish runnable foundations and report this exact dependency at demo; do not
train a replacement player in this Task.

### Training and critic contracts

`training/regime.py::TrainingRegime` and `training/execution.py::execute_regime`
own execution; `backends/torch/learner.py::Learner` owns train mode, Adam and
gradient steps. `SeatRoutedCollector` is currently a two-seat game collector;
it cannot become an eight-seat draft merely by changing reward signs.
`policy/prepare.py::GamePrepared` contains game tensors and two-seat
joins. `policy/draft.py::DraftPrepared` shares the Prepared input family,
with explicit phase and public seat/card axes. Keep existing game inputs and
checkpoint shapes unchanged. No observation-dictionary forward, fabricated game
observations, or second preparation inside a backend.

Use a distinct construction policy, with the configured backend injected, and
generalize Learner's trainable-policy annotation only to the narrow operations
it actually needs. Add a `TrainRotisserie` operation to the maintained regime
executor; the imported game player stays frozen while this operation creates
and updates the construction policy. Executor lifecycle, clocks, health and
artifact tracking remain the owners. Draft policy artifacts carry their own
schema/config/catalog/printing identities; do not pass draft weights to the
game-policy checkpoint loader. Reject an unsupported backend explicitly in
this first Torch implementation, rather than silently using Torch in a library.

`backends/torch/policy.py::forward` returns signed WDL expectation for a
categorical critic; scalar units follow `value_semantic`. Its
`win_probabilities` currently applies sigmoid, so it is not a universal reward
conversion. The experiment's signed opening scorer must use WDL expectation,
declared `signed_outcome` scalar, or `2*sigmoid(logit)-1` for a declared
`win_logit`. The scalar head is unconstrained: retain finite estimates outside
±1 rather than clipping or hiding that off-distribution diagnostic. Reject unspecified scalar semantics. Test these separately.
Read at the evaluated seat's first own published nontrivial decision, advancing
only the frozen player's actions beforehand. Average four samples: two deals
crossed with game seats. A game ending before that decision has no opening
critic observation; retain it as unavailable, never infer a value from outcome.
This is a declared first-decision proxy, not an initial-deck oracle. Both arms
must fully draft and build before reward; no critic calls on partial pools.

### Failures and supervision

`sim/native_game.py` and `sim/supervision.py::supervise_game` already supervise
`ChildProcess` games and acknowledge pending Commands durably before execution.
Reuse this route for full-game rewards/evaluation. Add a bounded opening-score
termination to that same supervised worker contract, distinguishing a successful
score observation from a completed game. Do not revive ProcessPoolExecutor
reward workers from the prototype. Construction picks also get a transcript
entry before native commit, bound to episode/revision/chooser.

Map settled game errors into `training/state/game_errors.py::GameErrorLedger`.
Persist planned reward IDs and dispatch/settlement before optimizing; a dead
worker settles every outstanding dispatched ID as interruption/infrastructure
failure with its last journal, stops that attempt, and leaves never-dispatched
IDs missing. It neither awards a draw nor silently retries. This avoids
depending on the separate cbb005 prototype repair. Known game errors follow
the existing 10% / 100-window / 100-warmup default; infrastructure/admission/
integrity errors stop immediately. Pin these defaults prospectively. No
automatic capacity recovery for this first run. Failed or incomplete reward
bundles contribute no gradient; retain exclusions and their selection bias.
With fewer than 100 samples, the error-rate warmup is not a quality guarantee;
report exact counts even if the ledger allows continuation.

## Chosen mechanism

Native `Rotisserie` in `managym/src/format/` owns initial supply, remaining
counts, all eight drafted pools, pick index and chooser. A successful pick
decrements one shared count and increments exactly one seat's pool. Reject
unavailable cards, wrong chooser and stale revisions without changing any
state. Expose a complete immutable public observation plus legal definition
choices. Conservation holds after every commit. At 360 picks, each pool has
45 cards and the environment enters construction through `LimitedBuild`.
Building each seat starts from its own pool; its construction is local until
all eight finished decks are revealed together, avoiding build-order leakage.
Draft supply and all drafted pools remain public to everyone throughout.

The same randomly initialized network selects draft cards and construction
additions. Width 64, two attention layers, four heads, dropout zero; learned
card embeddings start random, with no player embeddings or pretrained encoder
weights copied. Per-card features include remaining supply, each public pool's
count in chooser-relative seat order, own partial deck, and phase/pick/round
position. Native masks are exact, with one choice per distinct definition,
not per physical copy. Include basics only in construction. The public tokens
and tensor projection must carry every state item that changes legality or
order, with parity tests and no private deal/hand information. These are
pre-game decisions, not new in-game Actions; leave the game ABI alone.

Use episode-level policy gradient in a maintained update module, through the
existing Learner, rather than forcing the game collector/GAE onto eight seats.
For learner seat i, reward R_i credits **only that seat's** draft and build
log-probabilities: `-mean_i[(R_i - b) * sum_t log pi(a_it | s_it)]`.
Use a scalar running baseline from prior completed batches, detached and read
before this batch's rewards, gamma 1, no advantage normalization, entropy or KL
term; one Adam step/update, learning rate 1e-4, epsilon 1e-5, clip norm 1.
Keep the same update and hyperparameters in both arms. The player is eval-mode,
requires_grad false, never in the construction optimizer. Shared supply couples
returns but does not merge different seats into one temporal trajectory.

At an update, collect one complete eight-seat draft with fixed role assignments:
four live learner seats and four frozen opponents. Rotate assignments between
episodes/updates; only live seats supply gradients. Opponent slots alternate
between the frozen random initialization and a history checkpoint. Initially
both are the same initialization; after each update retain at most two earlier
learner snapshots, including initialization permanently. Select previous-only
history, never weights updated during collection. Record opponent identity per
seat. The two arms start from identical tensors, opponent population, seeds,
and schedules; use separate RNG streams for initialization, drafting, reward
deals, policy actions and evaluation. Different rewards must not advance draft
or evaluation schedule randomness.

Pair each learner deck with one frozen opponent deck from its draft via a
predeclared rotation (four pairs/draft). Game reward is the mean signed outcome
over the same four deal/seat samples used by value scoring. Only terminated
games award +1/0/-1. Require the whole four-sample bundle before crediting that
learner's trajectory; preserve every partial sample without replenishing it.
This intentionally measures performance against sampled draft opponents, not
an eight-player multiplayer Magic game.

## Bounded comparison, demo and records

One training seed, one update/arm initially. Each update has one draft,
four learner trajectories and 16 scheduled reward samples/arm. The first
comparison schedules 16 complete-game samples in the game arm and 16 opening
samples in the value arm, with 340 learner decisions/arm (four trajectories
of 85 draft/build picks). Drafted opponent actions remain recorded exposure,
excluded from gradients. Freeze this schedule and player identity in the single
report before execution; a source commit and Etude run ID identify execution.
This is exploratory, without a numeric strength prediction or adequate-learning
horizon claim.

Evaluate shared initialization and each trained endpoint against two fixed
opponent tables: seven initialization policies, and a deterministic reference
that drafts uniformly from remaining **definitions**, constructs uniformly from
native legal additions, and stops at 40. For each reference, place the candidate
in each of eight draft seats using fixed held-out sampling seeds; play against
seat `(candidate+4) mod 8`, both game seats on one deal. That is 32 games per
checkpoint, or **96 scheduled evaluation games** across shared initialization
and two trained endpoints. Training still requires two deals crossed with both
game seats per trajectory; evaluation's reduced deal count changes no reward
bundle. The reference tables stay fixed
across arms and updates. Never report symmetric live self-play's aggregate
50% as progress. Candidate-dependent drafting changes both final decks; deal
seeds align sampling schedules, but are exact paired final-deck deals only
within a retained deck pairing and its seat-swapped legs. Record this limit.

First execution has one numerical thread, one supervised game at a time and
a 30-minute whole-run wall cap, with 60 seconds/game and 4,000 deliberate
Commands/game. Execute value first, reserving half the post-admission remaining
wall time for each arm; game can use any unused value time. An arm deadline is
explicit interruption, and leaves the other arm's reservation available. Other
fatal errors stop both. Within each arm, train and retain artifacts before
fixed-reference evaluation, then evaluate initialization (value arm only) and
all requested updates from saved weights. No optimizer/baseline continuation
is added. Both arms therefore get an opportunity to learn before their own
evaluation consumes the cap. This is unequal measured cost at matched update
exposure, not an equal-compute result.

This prospective reduction follows QA's non-competent-player software run:
32 game rewards took 280 seconds, 32 opening scores 45 seconds, and games took
8–20 seconds locally. The revised schedule is 112 complete games (96 evaluation
plus 16 training) and 16 opening scores; about 16–38 minutes at that observed
range, so completion within 30 minutes is still not guaranteed. Preserve all
missing slots rather than adapt to scores or replenish them. Run locally only
after checking real capacity; no paid resource or work on the occupied MTG-349
host. A larger comparison is a new decision.

Create `experiments/tla_rotisserie.py` and
`experiments/tla-rotisserie.md` only. The script composes maintained owners,
not a trainer or independent rules implementation. Intended demo command:

```sh
uv run --extra artifacts --extra evaluation python experiments/tla_rotisserie.py compare --player <compatible-checkpoint> --out .runs/tla-rotisserie --seed 370 --updates 1 --seconds 1800
```

It shows complete draft transcripts, eight admitted decks per episode, identical
initialization receipts, per-arm update/exposure/cost rows, trained artifacts,
and fixed-reference actual-game curves alongside opening values. Missing player
admission instead produces a precise preflight refusal before any draft reward
work. A `prepare` subcommand needs no player and demonstrates one full 360-pick
draft plus eight native-legal builds, with supply totals 664 → 304. A
`--fixtures` controlled proof is labelled software validation and never appears
as measured comparison results.

Persist one typed expected schedule and transcript/artifact references, not a
second hand-maintained protocol/regime file. Receipts retain source/native/world
and input identities, printing-supply digest, frozen player digest and semantic,
policy checkpoints, role maps, seeds, Commands, planned/attempted/completed/
failed/missing counts, and per-phase CPU/wall cost. Keep worker CPU and parent
CPU separate before summing; distinguish shared-host elapsed from isolated
throughput. Report win/draw/loss, valid denominators, opening mean/range and
paired value-versus-outcome divergence by checkpoint/reference/seat. Plot
updates, draft decisions, complete-game exposure and measured cost separately;
equal updates are not equal cost. No replicated confidence interval from games
treated as independent training seeds. Preserve failures and completed replays.
Use Etude's existing immutable `artifacts/` rows/reference ownership, not
per-matchup metric names. Publish experiment data through the artifact manifest
before committing it; retain original source bytes and evidence identities.

## Alternatives, success and failure

Drafting independently per seat is rejected: it removes scarcity and the
public competitive interaction. A sealed-pool experiment is MTG-349's different
question. An opening critic on partial pools is rejected because it was never
trained as a draft critic. An experiment-only trainer/adoption shim is rejected
because it duplicates failure/optimizer owners and cannot establish compatible
player execution. Learning a draft critic/PPO is a possible later method, but
adds an estimator comparison before the requested reward comparison exists;
the chosen terminal-return update needs neither a draft critic nor bootstraps.
Historical replay under the player's old source cannot execute this new current
draft workflow without a separately pinned implementation; it is not a shortcut
around the compatibility dependency.

Wild success: retained seat maps make positional strengths and value exploitation
visible, every artifact reloads through its real owner, and the report explains
whether value reward saves measured work while improving actual games.
Wild failure: the critic prefers all-basic or incoherent decks, the player is
weak off-distribution, or missing/error games flatter the scores. Keep all-basic
decks legal, show deck composition and failure denominators, keep historical
opponents fixed for evaluation, and describe the negative result. Never insert
color/spell heuristics, hide poor decks, train the player, or reinterpret a
truncated game as a draw to rescue the comparison.

## Scope, internal slices and acceptance

### Delete — do not maintain

Completed compression cuts: remove the standalone uniform draft/build loop and
`DraftPreparation` schema from `manabot/drafting.py`; preparation, training and
evaluation use its `collect_draft` and `DraftEpisode`. Remove the collector and
catalog definitions from `training/rotisserie.py`; that module owns rewards and
training orchestration. All callers/tests move with the cut. Remove the redundant
stored `RewardBatch.stopped` flag (derive it from `stop_reason`) and the extra
checkpoint-only training-loop iteration (save initialization and each update
explicitly). These cuts are complete; no remaining deletion targets.
The copied `deck_rl.py`, `deck_sequential.py`, `deck_imitation.py` and
`adopt_pilot.py` are not promoted, repaired or imported. Existing corpus readers,
ordinary game training, game checkpoint binding, native Limited authority and
frozen reports survive unchanged. No Academy UI, new card mechanics, checkpoint
migration, paid campaign, default promotion, human challenge or auto-landing.

1. **Completed slice — native printing supply and draft authority.** Add checked
   metadata/set selection, native Rotisserie and Python bindings. `prepare`
   demonstrates the full draft and eight builds. Focused deterministic fixtures
   check all 664 copies, the three cross-set reprints, excluded bonus sheets and
   basics, endpoint snake turns, public projections, conservation, no stale/
   illegal mutation and final Limited legality.
2. Add typed prepared draft inputs and one random construction policy, maintained
   update and TrainRotisserie executor integration. Controlled asymmetric returns
   must update only their owner's rows; frozen player/history parameters never
   get gradients. Save/reload a draft policy and reproduce a fixed transcript.
   Preserve game Prepared and checkpoint behavior in existing tests.
3. Add supervised opening scoring and comparison/evaluation composition. Inject
   worker exit, engine error, truncation, deadline and partial bundles; every
   dispatched sample remains accounted for and zero failed rows learn. Test
   reward units and first-own-decision perspective independently of game wins.
4. Require supported compatible competent-player admission. Run the smallest
   bounded comparison above if admitted and capacity permits; otherwise retain
   a concrete dependency report plus runnable foundations. Stop at interactive
   demo. Do not mark the full experiment outcome delivered on fixtures alone.

Gate runs the broader acceptance checks after implementation:

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 -E 'test(rotisserie) | test(limited) | test(printing)'
uv run --extra dev --extra artifacts --extra evaluation pytest tests/training/test_deck_building_foundations.py tests/training/test_draft_preparation.py tests/training/test_rotisserie_training.py tests/env/test_rotisserie_bindings.py tests/training/test_opening_rewards.py tests/training/test_learner.py tests/model/test_policy_catalog.py tests/test_package_boundaries.py tests/eval/test_experiment_files.py -q
uv run --extra dev --extra artifacts pytest tests/training/test_recovery.py tests/training/test_game_error_recovery.py -q
uv run --extra artifacts --extra evaluation python experiments/tla_rotisserie.py prepare --out .runs/tla-rotisserie-prepare --seed 370
```

Expected: all tests pass; prepare retains 360 legal commits, eight pools of 45,
eight admitted 40-card main decks, and remaining supply 304. Rebuild bindings
from the repository root after Rust changes, atomically install the matching
interpreter extension, format all Rust members, run clippy and the debug native
suite before landing. Follow docs/development.md for any additional affected
area checks; adding the new Prepared branch must run existing observation and
backend contract tests, not only draft tests. Keep tests under 300 seconds and
use fixtures for failure/load conditions. No experiment-schedule test suite.

Done when the runnable demo carries native public draft choices through legal
construction, owned gradients, admitted frozen-player rewards and fixed-reference
complete-game evidence, with a readable comparison and every attempted sample
accounted for; or the Task's permitted dependency handoff contains runnable
foundations and the exact missing compatible-player identity. The latter is an
honest blocked experiment, not a strength result or completed comparison.

## Retained preparation and admission findings

Earlier source `910b777a404ce36d1457d5a6b4c1edb3faa1662c` retains the native
implementation handoff and review history. The first preparation retained 360
picks, eight legal decks, 664 → 304 supply, 680 intent rows, 0.119 s wall and
0.085 s parent CPU. Receipt: `.runs/tla-rotisserie-prepare-recorded/`.
Current-source admission matched the expected frontier checkpoint digest and
refused naming/world binding; `.runs/tla-rotisserie-player-admission-final.json`
retains the exact error quoted above. These observations are preparation and
admission evidence, not scored games or training results.

Slices 2–3 changed no Rust. Their focused validation and the controlled
`compare --fixtures` receipt (one synthetic update, 41 learner choices, two
legal decks, zero reward games) are recorded in `experiments/tla-rotisserie.md`.

## Concept review, 2026-11-14

Outcome for loop-or-next: **nothing to change; no open product choice**.
Re-read the revised bounded schedule against the implementation (now committed at `7ca14f96dc`).
The earlier QA feedback is already implemented: value first, half the remaining
post-admission time reserved per arm, one draft/update, one evaluation deal,
and training/artifact retention before evaluation. No further implement direction
is needed from this review. Proceed to gate and the permitted dependency handoff.
This review adds no runtime or strength evidence.

One comparison remains one evidence directory containing two executor-owned arm
attempts. An arm deadline interrupts that arm; it does not erase a trained
artifact or the other arm's reservation. Other fatal errors stop both arms.
The operator reads each run status together with expected checkpoint counts in
`comparison.json`; an unstarted evaluation has 32 missing games, not a zero
win rate. Native Rotisserie/Limited own choices; Prepared/policy/Learner own
representation and seat credit; the existing executor owns clocks and artifacts.
Draft artifacts remain distinct from game-player checkpoints.

Normal path: each arm credits four learner trajectories only from complete
four-sample bundles, saves the trained policy, then evaluates saved weights.
Both fixed references, all eight draft seats and both game seats remain required;
96 evaluation games plus 16 training games and 16 opening scores are scheduled.
The cap bounds opportunity, not completion: value evaluation can time out with
its endpoint unscored, and the game arm can still start under its remaining
budget. A slow training bundle can also consume an arm's time without an update.
Report the incomplete comparison; never shrink the schedule or infer a gain.

Failure/recovery: a dispatched worker failure retains its last journal and
settlement; undispatched slots stay missing and incomplete bundles get no
gradient. Preserve the directory and use a separately identified attempt after
repair. Policy reload is not optimizer/baseline/schedule resume. Keep all-basic
legality, scalar extrapolations outside ±1, unavailable early-terminal opening
values and pair-local deal limitations visible. Structural admission and the
non-competent QA player establish no competence. The frontier checkpoint's
supported-loader refusal remains the measured experiment dependency.

Show next: the revised schedule and deadline accounting, native preparation,
controlled update and exact admission refusal at demo. Usage docs and the local
QA instructions already describe these paths; no proposed behavior is added.

## Compression validation, 2026-11-14

One collector now drives preparation, training and fixed-reference evaluation;
this removes drift in legal masks, sampling, intent journals and final admission.
`DraftSetup`/`DraftEpisode` retain provenance for interrupted and completed
collections. `RewardStatus` is declared once. No deletion targets remain.

Provider continuation, 2026-11-14: derive `RewardBatch.stopped` from its retained
reason so the two cannot disagree. The training loop now uses the same one-based
update numbers as its plans, metrics and artifacts, with explicit initialization
and post-update saves. Extend the existing executor fixture to two updates to
check all checkpoints and accumulated exposure; keep the evaluation-timeout
case. Correct QA's stale evaluation-before-training guidance and 64-game count.
Receipt fields, sampling, rewards and deadline identity remain unchanged.

`uv run --no-sync --extra dev --extra artifacts --extra evaluation pytest tests/training/test_opening_rewards.py tests/training/test_rotisserie_training.py -q` — 24 passed in 7.39s before adding the second-update case; `uv run --no-sync --extra dev --extra artifacts --extra evaluation pytest tests/training/test_rotisserie_training.py -q` — all 8 passed in 3.41s with that case. Ruff, diff checks and `uv run --no-sync python scripts/check_loopflow_workflows.py` passed. No measured comparison launched.

`uv run --no-sync --extra dev --extra artifacts --extra evaluation pytest tests/training/test_draft_preparation.py tests/training/test_rotisserie_training.py tests/training/test_opening_rewards.py tests/test_package_boundaries.py tests/eval/test_experiment_files.py -q` — 50 passed in 14.41s.
`uv run --no-sync --extra artifacts --extra evaluation python experiments/tla_rotisserie.py prepare --out .runs/tla-rotisserie-prepare-compress --seed 370` — 360 picks, eight admitted decks, 664 → 304 copies. Ruff check/format and diff checks passed. No reward comparison launched.

## Bounded schedule revision, 2026-11-14

Graph feedback selected smaller prospective exposure and reserved arm time after
QA found initialization evaluation could consume the entire cap before learning.
Delete — do not maintain: the evaluation-before-learning loop, whole-game-arm
first ordering, and generic stop errors that erase deadline identity. Preserve
fixed references, every draft seat, swapped game seats, pair-local deals,
previous-only opponents and complete four-sample training bundles. No remaining
deletion targets. No scored competent-player run has started.

Remaining: gate/review and the unchanged compatible competent-player dependency
handoff. No measured comparison claimed.

`uv run --no-sync --extra dev --extra artifacts --extra evaluation pytest tests/training/test_opening_rewards.py tests/training/test_rotisserie_training.py -q` — 24 passed in 7.51s; includes update/artifact retention before evaluation timeout, missing denominators before drafting, dispatched/raised deadlines and both reference/game-seat crossings. Ruff and diff checks passed.
`PYTHONPATH=. uv run --no-sync --extra artifacts --extra evaluation python /tmp/check_rotisserie_order.py` — controlled injected-clock composition: value interrupted at its 900-second reservation, game still received 900 seconds, both run identities retained, 64 missing and 32 completed evaluation slots represented. No games or real player admission; the temporary harness substitutes execution and clock only. This verifies composition, not the 30-minute real-runtime forecast. The harness
is not tracked (no per-experiment schedule tests); arm order and reservation
live in `experiments/tla_rotisserie.py::compare`.
