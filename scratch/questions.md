# MTG-698 working notes

## MTG-698 kickoff assumptions (2026-12-03, headless)

- **Card-type flags:** Included all 9 CR `CardType` variants (`is_instant`, `is_sorcery`, `is_kindred` in addition to the 6 permanent types) plus `is_legendary`; excluded set-specific subtypes (`is_ally`, `is_lesson`). Reversible before training starts.
- **Sideboard encoding:** Used `zone = 0` + `outside: FLAG` (keeping `ZONE` category size = 8 = `POOL_ZONE`) rather than adding `SIDEBOARD_ZONE = 9`, matching CR 400.11 and v11's `card::OUTSIDE`.
- **Sideboard emission gating:** Gated remaining sideboard inventory on IR-derived `accesses_outside_game(CardDefId)` over viewer-disclosed decks/visible objects (plus unconditional `revealed_outside_game()`), because our CPU probe on `tla-frontier-c5fba4-w64.json` showed all 134 TLA decks carry 12–19 leftover draft-pool sideboard cards and unconditional emission slows `ScenePolicy(64, 4, depth=2)` by +26.9% (+15 nodes) to +79.4% (+30 nodes) while zero TLA cards access outside-game cards.
- **Bloodbending Learn fixture:** Kept `caster`'s own disclosed sideboard visible during `controlled`'s `Decision::Learn` (matching `Observation.agent_sideboard` and CR 100.4) while asserting `controlled`'s sideboard (`hidden`) is strictly absent from `scene.nodes`, `SceneInput` is identical across `hidden` values, and neither sideboard appears in Learn offers.
- **Paired v1 Scene control:** Planned 2 fresh matched v1 Scene seeds at stack base `50dd3c8fa9` (same R14 batched scoring, same L4 window) rather than comparing wall time against pre-R14 unbatched `tla_scene_parity` timings, paired with a temporary read-only v1-layout compatibility adapter (`# compatibility: remove in 0.4.0 (scene-v1-layout)`) that zeroes off-battlefield P/T for v1 weights during head-to-head evaluation on 64 held-out `pools-v2` deals.

## MTG-698 concept-review choices (realign, 2026-12-03, headless)

- **Panel:** took the first 64 deck-disjoint pairs in corpus order (indices 0–73 minus 5, 6, 8, 15, 26, 27, 30, 35, 38, 49), keeping original seeds and seatings. For ship-review.
- **v1 Scene in evaluation:** limited to an evaluator-local v1 reader in the TLA scoring job that rebuilds v1 graph membership; ordinary loader and Academy keep the writer-revision refusal. General cross-version serving is a separate product decision. For ship-review.

## Sync onto main

Kept the MTG-698 plan, both review pages, and this task's notes. Accepted main's cleanup of the inherited MTG-609 scratch files and notes.

## Pass 1 projection evidence

Started at `c70c52f7b1097f2fe3e840d25277b083b3b55c9d`. Scene binds the exact
outside-game copies in the published action space and the selected or publicly
revealed copies. An identical copy without a published slot stays in inventory.
A remembered rank reads the exact object when the known definition still
matches. A remembered fact without that match reads its disclosed printing.

The matched CPU timing used dev builds of the pass-start revision and the
completed slice, one Torch thread, `ScenePolicy(64, 4, depth=2)` in train mode,
and chunks of 16 decisions. TLA sampled the 13th and 34th published decisions
with the native heuristic from eight neighboring pairs among the first eight
frontier entries, wrapping the final pair. The sideboard workload used eight
Pop Quiz fixture pairs at priority and Learn. The figures are medians over
30 chunks after five warmups. Peak process RSS was 528 MiB.

| Workload | Packed bytes before → after | Nodes before → after | Offers | Project ms | Pack ms | Prepare ms | Forward ms | Backward ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pop Quiz | 24744 → 50856 | 200 → 248 | 56 | 0.283 → 0.327 | 0.087 → 0.123 | 2.093 → 2.373 | 5.190 → 5.349 | 7.792 → 7.953 | 15.393 → 15.993 |

Open opening decisions covering all 134 frontier decks emitted zero
outside-game rows. The TLA probe retained the same node and offer counts.

The directed Scene and Learn Python checks plus package boundaries passed
`109 passed, 1 skipped` in 15.65 s. The final projection, checkpoint reopen,
vector replay, and train-mode CPU fused-Adam checks passed
`20 passed, 1 skipped` in 2.49 s. The latter skip was CUDA BF16.
All five directed native Scene tests passed in 38.18 s including the
build, and the native Learn sideboard test passed in 0.06 s. The two-stream
CPU collection and learner smoke completed in 3.53 s.
`scripts/public_api.py check`, Rust formatting, and Python lint passed.
The verifier preflight found Maturin missing. The dev wheel was built using
the cached Maturin executable. The generated full Rust and card checks are
deferred to CI, so there is no `verify_plan.py` receipt for this pass.

## Pass 2 writer parity

Started at `0aece2479217d7b34a036d769dc4f51c26df21d9`. The scoring reader
admits the exact Scene layout written by `50dd3c8fa9`. A remembered library
rank still joins its live card for the current reader. Excluding those
positions from interchangeability prevents a remembered rank from
disabling unrelated stacks. The v1 reader rejects a deal with a join through
a remembered-only occurrence or any outside-game node. Other deals using
the same weights keep playing. Ordinary checkpoint admission keeps the
writer-revision diagnostic.

The cross-revision CPU probe used a dev wheel built from the writing
revision and its own seed-609 `ScenePolicy(16, 2, depth=1)` checkpoint with
nonzero edge-message weights. It inspected and kept a card with Opt and
played four complete closed-list games from held-out deal 0 with the native
heuristic, starting the vector at seed 40900 and resetting scalar engines
to its exact per-slot seeds. Scalar and vector state digests agreed after
each command. Across 2,200 forwards and 2,721 decision reads, including
1,119 ranked library occurrences, the writer and scorer produced the same
node rows, counts, joins, runtime programs, and offer slots. Legal logits
and values were bitwise equal. The canonical probe output SHA-256 was
`2fb386511c730bb57f5b00afeccd278c2570e01f3fa458b5f20ee284a697ceee`
under both revisions.

The scorer rejection and replay fixture, current checkpoint reopen and
word rebinding, mixed scalar/vector replay, Academy scoring, train-mode
CPU fused-Adam parity, package boundaries, multiplicity, and board-fact
tests passed (67 passed, 2 skipped in 51.42 s). The remembered-rank
stacking regression passed in 0.70 s. The five directed native Scene tests
passed, with a 38.50 s build and 0.08 s execution. The API contract and
formatting checks passed. CUDA BF16 and MLX were unavailable. The verifier
preview selected the complete card and conformance suites, which are
deferred to CI under the implementation step's local test scope. This pass
has no full verifier receipt. The L4 timing and playing-strength result
remain open.

## Pass 3 experiment choices and local checks

Started at `c5bd7ff8bf7aefa0b330d00d7df7a19aacc84082`. The experiment
freezes the panel, prediction, and active-time rule at `8281f3574`. It
uses single-run RunPod L4 rentals through `mtg344-l4`, with 3.5 hours
per medium arm. The score prediction is a 55% mean across the two
paired seeds. Each equal-time comparison uses the smaller u400 time as
the shared budget. The faster arm keeps its u400 checkpoint and the
other uses its latest checkpoint within that budget.

The scorer resolved all 64 pairs from the real pool corpus. Their 128
seats had zero native deck identities in the 134-deck training roster
and 30 main-deck card names absent from its main decks. The verifier
passed all 221 checks in 59.55 s after rebuilding stale native artifacts.
The public API check, package boundaries (51 passed, one skipped), and
targeted training checks (three passed, CUDA skipped) passed. A local
two-stream CPU smoke reached u10 in 58.05 active seconds and reopened the
checkpoint. All four legs of deal 40900 passed Command replay. The
Etude report rendered from the CPU smoke records.

The shared launcher database requires Etude 0.5.3. Launcher operations
used that client through a temporary uv overlay. Training and the local
smoke used the locked 0.5.1 environment. The shared SSH launcher needed
the Doppler provider and storage settings for its individual commands.
The first admission failed before acquiring a machine because the R2
grant token was absent from the command environment. Supplying it
allowed the same frozen smoke to start.

Scored the frozen panel on four local Torch CPU workers in float32,
using the same scorer that replayed the stored L4 smoke. All training
arms reached u400 and the comparison's 800 deals passed Command replay.
The positive score and speed prediction was refuted. See the experiment
report for the run IDs, metrics, and checkpoint pins. Etude confirms
all rentals deleted. RunPod has a six-hour last-billing-hour settlement
delay, so the report records the launcher's provisional total for
reconciliation at ship review.

## Second concept review (realign, 2026-12-03, headless)

- **Disturb mana value is a native legality fix, not only a Scene column.** Fix the shared `CastChoices` read so Void Winnower stops forbidding odd disturb Auras; call out the legality change at ship. Frozen TLA scores stand on their writing revisions.
- **Inventory gate:** main deck + visible in-game cards; the sideboard never enables itself. Exact reachability passed over for per-decision cost. For ship-review.
- **Keep the card frame as the private Scene layout** despite the refuted 55% / 1.05× prediction — ship-review decides.

## Pass 4 review fixes

Started at `61629183d3f3a38b2ffdb4892b089370d6ae6b98`. The cast and Scene
fixes are in `a1c08464e`. The report selection and its schedule check are in
`edd11456f`. The report derives names from the frozen deal definitions, so
rendering retained results does not need to reload the source deck corpus.

The four Pass 3 training arms reached u400 and all 3,200 scored games passed
Command replay. The joint prediction was refuted with 51.0% at equal updates,
43.4% at equal time, and active-time ratios of 1.0550× and 1.0526×.
Re-rendering from the local Etude records confirmed first-seat scores for all
14 panels, including 137/256 and 124/256 in the primary pair and 51/64 and
53/64 in the earlier-self pair. The HTML is at
`/tmp/mtg698-scene-comparison-report/tla_scene_object_stats.html`. Final
RunPod settlement remains with ship review.

The directed Disturb, Void Winnower, modal, Adventure and Omen checks passed
(11 tests, 35.14 s build and 0.113 s execution). Three native Scene tests
passed (35.12 s build and 0.05 s execution). The verifier's dev extension
built in 65 s. The focused Python Scene, scorer, and boundary checks finished
with 73 passed and two environment skips in 15.23 s. The pinned v11 pilot
replay, bounded Learn encoder, and two-stream CPU collection and learner
smoke all passed in 4.08 s. The final report schedule check passed in 0.94 s.
Public API and formatting checks passed. The verifier preview selected
all 17 card binaries plus the rules and conformance suites. Those broad
checks go to CI under the local test scope, with no full verifier receipt
for this pass.

## Third concept review (realign, 2026-12-03, headless)

- **Public spell mana value:** the review's only Fix here. Carry the rules value on the spell observation with an optional JSON field (permanent `front_mana_value` precedent) rather than patching each consumer. Changes what v11 sees on a Disturb stack; for ship-review.

## Pass 5 public stack mana value

Started at `9989e065553922100b5cfd1fc6f78e3005f3e9b1`. In `12a690d72`,
Drogskol Armaments reads 2 for both seats in the stack getter and rendered
decision. The v11 effective column reads 0.2 and its printed column reads 0.0.
Observation JSON writes `effective_mana_value` only when it differs from the
face cost with X. The field round-trips, and older captures use the recorded
face cost and X. Exude Toxin with X=1 still reads 3 and omits the optional
field. The checked-in protocol schemas describe the separate experience
projection and had no stack field to update.

The pass-scoped verifier passed in 128.504 s with 98 card observability tests,
58 native observation tests, and 112 Python tests. The pinned pilot, package
boundaries, and directed stack text test passed with 53 passed and one MLX
skip in 13.60 s. The public API snapshot, Rust formatting, and targeted Python
formatting and lint checks passed. Broad card, rules and conformance suites
are deferred to CI.

## Pass 6 printed costs in text decisions

Started at `98371620f6c2dd165264e2314433e09c3fa7090d`. The renderer in
`bac8f2424` uses the bound definition when its face and cost describe the
occurrence. The definition distinguishes a printed `{0}` from an absent
cost. An occurrence without a matching definition keeps its recorded symbols.
Exude Toxin binds Scavenger Regent, so its spell line keeps `{X}{B}{B}`.
Older captures and off-stack observations can omit the count of `{X}` symbols.
When the other symbols agree, the matching definition supplies the full cost.
The prompt format is labeled `manabot-text-11`; native captures keep their
existing format.

The pass verifier ran against the starting commit and passed 389 tests in
60.232 s. It covered both viewers at the Disturb and Exude Toxin priority
stops, cold Command replay, zero and differing costs, and the legacy X
projection. The LLM native game replay, pinned pilot and package boundaries
passed with 56 passed and one MLX skip in 26.45 s. The public API snapshot,
targeted Ruff checks and `git diff --check` passed.

## Pass 7 absent occurrence costs

Started at `b68c3d06451509dbb7f8a92666b83d0308600651`. Both manifest and
face-up Clone fixture assertions reproduced the spurious `{0}` before the
fix. The shared formatter in `d2ff7d82a` suppresses the ambiguous fallback.
The public mana value, controller's printing link and target alias still
render. Bound `{0}`, unbound `{B}`, Exude Toxin's `{X}{B}{B}` and disturbed
Drogskol Armaments passed their existing controls.

The pass verifier passed 221 tests in 10.420 s. The directed text, manifest,
Scene face, Exude Toxin cold replay, pinned pilot and package-boundary checks
ran in 57.39 s with 190 passing and one skip for unavailable MLX. The public
API snapshot matched in 0.78 s. Targeted Ruff and diff checks passed.

## Compress verification

The v1 scorer keeps native value offsets and reads the writer's column prefix.
Compared with the repacker at `d7d8dc256`, all 35 prepared arrays matched
exactly on four selected rows from two native batches, including a repeated
remembered library position and a scry decision. This checks scorer parity
locally against the pre-compress implementation. The frozen TLA results
remain attributable to the revisions in the report.

Five native Scene tests and 19 focused Python tests passed with the rebuilt
extension. The vector checks covered an unsupported v1 deal beside a valid
deal, a checkpoint failure shared by matches, and draining failures before
backfill. All three passed again after preserving held-match error order.

## card_frames toggle (realign, 2026-12-04, headless)

- Pre-field checkpoints infer `card_frames` from their recorded `ObjectNode` columns rather than adding a Scene layout version; the column list already names the layout. For ship-review.
- The evaluator-local v1 column rebuild is deleted in favor of `card_frames=False`; the scoring job keeps a fail-closed graph guard so the frozen u400 comparison stays writer-exact.

## Pass 8 card frame layouts

Started at `cb0181aa7bebcedcbaf7ca3d5a66f52826068901`. In `b23bb223d`,
native projection leaves off-battlefield power and toughness zero by default.
The ordinary reader recognizes both column lists and infers the flag for
pre-field checkpoints. The arena retains the shared Scene projection
fingerprint because the opponent registration enters the policy seed. A
per-layout fingerprint during verification changed that seed and changed a
frozen result. Checkpoint metadata already binds the exact per-policy columns.

Both u400 checkpoints per seed reopened from their pinned bytes. All eight
games on TLA deal 40900 passed Command replay, with identical policy seeds and
the recorded per-leg v2 scores (0, 1, 1, 0) for both seeds. Six action sequences
differ from the frozen run. The published u400 evidence remains attributable
to its recorded revision.

The timing probe used the writer checkout at `5f738809e`, whose engine and Scene
source match `50dd3c8fa9`. The Pass 1 note did not retain the exact seeds. This
probe used 609 plus the pair index, the same eight neighboring frontier pairs,
and their 13th and 34th decisions. Across both workloads the native values
buffers were byte-identical to the writer. Open packed bytes were 104,160 and
104,264. Closed bytes were 69,216 and 69,320. The extra 104 bytes in each chunk
were 64 bytes of decision metadata and 40 bytes in the program token table.
The open and closed chunks retained 879 and 567 nodes respectively, with 46
offers apiece. Whole-chunk medians varied from 210 to 330 ms open and 208 to
413 ms closed on the writer, and 157 to 274 ms open and 161 to 398 ms closed
with the toggle off. Host timing variation prevents a CPU speed comparison.

The dev wheel built in 117 s. Directed Python checks passed with 128 passed
and three environment skips in 128.04 s, including Academy Watch, scalar and
vector play, train-mode CPU parity, rolling save reopen, and package
boundaries. The final ABI and schedule checks passed in 1.73 s. Five native
Scene tests passed in 0.06 s after a 113 s build. The public API snapshot,
Rust formatting, Ruff, and diff checks passed. The pass-scoped verifier
selected every card binary and representative rules and conformance suites.
Those broad checks are deferred to CI with no full verifier receipt.

The pinned FDN corpus is available from the manifest cache. The first 128
playable held-out pools contain 262 main-deck printings. Nine normalized
program words across Ajani, Caller of the Pride, Elenda, Saint of Dusk, and
Nine-Lives Familiar are absent from each stored u200 and u400 checkpoint. Including
sideboards adds Hidetsugu's Second Rite to the affected printings and leaves
the missing-word count at nine. Pass 9 should record the admission result
alongside the measured TLA u200 scores.

The four u200 raw milestones were downloaded from their Etude receipts and
verified by digest and size. The local references are staged in
`.runs/tla-scene-object-stats/u200/checkpoints.json`. The training job declaration
check confirmed that the expanded job requests card frames and the historical
job submits the config fields its writing revision accepts.

## Pass 9 checkpoint readouts

Started at `19005e58a6fedf166872b356c540e545472f8036`. Local Etude took 527 s
to score the four staged u200 checkpoints in float32 on four CPU workers.
The 1,536 valid first-seat scores in Etude's sealed blocks matched the arena
rows by deal and leg. All games passed Command replay. The frozen u400
head-to-head intervals also reproduced from the original arena rows with
the same bootstrap code. The FDN scan verified the pinned corpus and all
eight checkpoint digests and reproduced the nine missing keys in 1.46 s
with the bytes already local. The readouts cost USD 0.

The score and replay evidence is under `.runs/tla-scene-object-stats/u200/`,
with Etude's sealed run in `receipts/` and arena diagnostics in `outputs/`.
The report preserves the previous u400 evidence byte for byte. The verifier
preview selected integration. The prose-only pass used the scoring and
coverage checks above, and the integration build is deferred to CI.

## Seventh concept review (06df9d117) — open for ship review

- FDN zero-shot is now scored through ordinary serving (unseen word keys get zero embeddings) with the nine-key gap published beside the scores. The Pass 9 coverage gate was a second admission rule, not the reader's contract. Alternative — requiring a trained row for every word — passed over: it answers a different question and would exclude the unseen cards of interest.
- Default-layout cost: object value buffers are byte-identical to the writer; packets carry +104 bytes per chunk shared by both layouts. CPU wall time is unresolved on this host. Ship review decides whether a quiet-host paired timing is a ship condition.

## Pass 10 FDN scoring and host program sharing

Started at `14cc27c6b614f5dd59c78eb028808026c0d50b90`. The FDN scorer reuses
deal seeds 40900–40963 with an FDN arena name and the standard policy cache.
The pinned weights and the nine zero-embedding rows in each of the eight
loaded policies were verified directly. All eight policies in one process
shared the same expanded printing programs and bound integer table. The
before-and-after CPU probe hashed 128 logits and value outputs across the
eight checkpoints, two FDN deals, both deck orders and four decisions. All
eight hashes matched.

Etude sealed all 768 FDN deal matchups in
`tla_scene_object_stats/tla-scene-object-stats-fdn.7598c7ffd967`. The sealed
first-seat scores matched the arena scores by deal and leg. All 3,072 games
passed Command replay. The three matchups on FDN deal 40900 also reproduced
all 12 before-and-after leg scores, actions, Commands and state digests.
Local evidence is under `.runs/tla-scene-object-stats/fdn/`.

The public API snapshot matched. Focused CPU checks covered checkpoint reopen,
program binding, stacking, collection and learner parity, the frozen TLA scorer,
viewer safety and package boundaries. The two selections passed 90 tests
with three skips in 145.82 s and 30 tests in 86.50 s. The pass-scoped verifier
rebuilt the native dev extension in 15 min 02 s, then reached the five-minute
watchdog in `test_scene_and_v11_share_paired_tla_games` during scalar replay.
The isolated retry also reached the watchdog during training-input hashing.
The full integration check is deferred to CI.

## Pass 11 (realign after eighth review)

- `FrontierConfig` v11 + `card_frames=True`: chose a configuration error over inferring `policy_input="scene"` from the flag (headless, reversible). Inference would silently switch trunk, input and heads together.

The pass started at `0c1a1bfab`, which already merged `9b7f9d32d` with
`ObjectLki`, face-based permissions and cleave handling intact. The debug
Dig Up test passed in 0.10 s (0.69 s wall time for nextest). The focused recipe
and ledger checks passed in 2.52 s. The public API snapshot matched in 5.13 s,
and package boundaries passed 51 tests with one MLX skip in 89.14 s.

The pass verifier rebuilt the synced dev extension in 16 min 35 s and found
the Etude discovery list had missed `tla_scene_object_stats`. The list now
includes it. Discovery, Disturb and the frozen Scene registration fingerprint
passed together in 2.05 s. The verifier rerun from `0c1a1bfab` passed all 283
tests in 28.140 s including the warm wheel build. Evaluation CI owns
`test_scene_and_v11_share_paired_tla_games` after the earlier local watchdog exits.

## Pass 12 Scene layout ownership

Started at `8e2302882527a2ebbb9a38af629b47490734c626`. The sync brought in
MTG-671's `.lf/scratch/` files. MTG-698's plan and tour remain in `scratch/`,
where the plan matches `9ede97d63`.

The unreadable receipt stores the layout in its private context as
`scene_card_frames`. Older receipts that omit the key use the 20-column layout.
Both regressions reproduced on the starting code. The focused checks passed
11 cases in 9.78 s, and the four retained u200 checkpoints for seeds 60903 and
60904 registered at cap 64 in 2.80 s. The public API snapshot matched in 1.98 s,
and package boundaries passed 51 tests with one skip in 48.26 s.

The pass-scoped verifier passed in 395.112 s, including the dev extension
rebuild and 243 tests with two skips in 98.39 s. Its receipt is
`.cache/verify-plan.json`. The mixed Scene/v11 scalar replay in
`tests/eval/test_vector_eval.py` remains CI-owned on this head. No new
scoring or rentals were needed.

## Scene compression checks

At seed 609 on CPython 3.13 arm64, both seats played 13 Islands and 11 Opts
(10 opening nodes), then 13 Islands and 11 Pop Quizzes with two Combustion
Techniques in each sideboard (12 opening nodes). Against the extension at
`03961598a`, every packed table matched in byte length and SHA-256 for both
layouts on both openings. Storing the 14 evergreen flags as booleans reduced
the native node's Python `__basicsize__` from 248 to 200 bytes in both layouts.
This measures the fixed object allocation. Wall time remains unmeasured.

Four directed Rust Scene tests and 19 focused Python cases passed. They cover
both checkpoint layouts, historical column inference, sideboard disclosure,
hidden-printing equality, and replay of the same unreadable decision from a
live attempt and from disk. The public API snapshot matched.

# MTG-705 working notes

## MTG-705 Slice 2 (attack tax)

- Attack-tax offers keep each prefix payable, but the CR 506.5 "can't attack
  alone" partner rule can still force the last creature to attack a taxed
  player it can't afford. Taken: no special case (no current card combines
  them). Revisit if a Ghostly Prison-style card meets a "can't attack alone" one.
- Two taxes summing is covered by the code path (`attack_tax` folds every
  functioning `AttackTax` of the defender), not by a test: a second Dáin dies to
  the legend rule. Add the test when a nonlegendary taxing card lands.

## MTG-705 Slice 3a (provenance and restricted dynamic mana)

- `Condition::SpentManaFrom` from the plan is `Condition::TriggeringSpellManaFrom`:
  it reads only the triggering spell, named beside `TriggeringSpellMatches`.
- Slice 3 split: Smaug and Woodland Weavemaster landed first; Bolg's Company's
  chosen-sacrifice mana ability touches the payment search, decisions and
  their projections, so it is its own pass (3b).
- `AddOneColorManaValue.restriction` sits beside `creature_purposes` rather
  than replacing it, to keep existing learning tokens unchanged.

## Slice 3b (Bolg's Company)

- CR 605.1a guard: no new check was added. `is_mana_suffix_effect` already admits only life, damage-to-player and self-counter instructions, and no `PaymentCost` moves library cards, so a draw, mill, search or library put sends the activation to the stack. The doc comment names the rule; the directed test covers draw and mill.
- `mana_parts` rejects an activation with both a chosen tap and a chosen sacrifice (no printed card yet). `ManaActivation.chosen` holds one chosen-object cost.
- Payment search sets `present = false` when it sacrifices a candidate, so it can't tap that candidate for the activation's own fee afterwards. A fee-bearing chosen-sacrifice mana ability whose sacrifice is also a mana source would be under-offered; none exists.

## Slice 4 (equip identity, Kíli, Dwarven Mauler)

- Kíli's {0} is a payment-time choice: `cost_components` leads with
  `AnyOf([printed equip cost, Pay {0}])`, not an announcement-time branch
  like a spell's `additional_cost`. The choice is offered only when both
  branches are payable. Taken because activations have no announcement-time
  branch index; revisit if review wants CR 601.2b timing exactly.
- `equip_abilities_activated` counts equip abilities whose payment completed
  (CR 602.2i), so a declined {0} still uses the first equip of the turn.
- `public_api.py record` also recorded Slice 1's `Keywords.storied` and
  `Player.enduring_story`, which earlier slices had left out.

## Slice 5a (event-history triggers)

- Batch deaths are one trigger-only `GameEvent::DeathBatch` per simultaneous
  event batch (`proposed_event.rs`), built from each committed battlefield
  departure that arrived in a graveyard. Every destroy, sacrifice and
  state-based death runs through an event batch. The observation-only
  `PermanentsDied` (state-based deaths only) is unchanged, so policy history
  does not move.
- `GameEvent::AbilityActivated` is trigger-only and emitted only while the
  `TriggerIndex` watches it, so ordinary payments add no pending events,
  hash input or census marks. A loyalty activation emits it beside the
  ledger's `LoyaltyAbilityActivated`; `ActivatesLoyaltyAbility` stays.
- `PutsCountersOn { kind: None }` fires once per `CountersPut`, which is per
  counter kind. One instruction putting two kinds on one Goblin (none in the
  catalog today) would trigger The Great Goblin twice instead of once.
- Desert Were-Worm (total attack power history, v11 column, schemas) moved to
  the next pass.

## Slice 5b (Desert Were-Worm)

- No `TurnState.attack_batch_powers` log. `AttackersDeclared` is stamped
  with its `total_power` and the player's `earlier_max_power` (the
  `LifeChanged.gain_ordinal` pattern), and `PlayerTurnHistory`
  keeps one `max_attack_batch_power`. "First time with total power >= n" is
  exactly `earlier_max_power < n <= total_power`, for every n. One stored
  fact serves rules, the v11 column and the wire. Limit: `TotalPowerAtLeast`
  supports `nth: Some(1)` only (debug-asserted); a "second time" card would
  need the per-declaration log.
- Total power sums each attacker's layered power at declaration; a negative
  total reads 0. Thresholds and the history are `u32`.
- The text observation says "attacked with up to N total power at once".

## Slice 6 (parity, namesake discard, threshold graveyards, two-player targets)

- "Same name as a legendary permanent you control" is
  `SourceRelation::NamesakeOfLegendaryYouControl`, not a new
  `CardPredicate.same_name_as_controlled` field: it relates the candidate to
  the asking source's controller, like the other source relations, and
  `PredicateSource.legendary_name_you_control` supplies the board read the
  way `exiled_name` supplies linked exile. Card-only matching has no source
  board, so a reader without an asking permanent answers false.
- `EffectValue::GraveyardsAtLeast { cards }` has no `who`: "each graveyard"
  always means every player's. It reads the game directly in
  `read_bound_value`, so every environment answers it.
- The entry choice kind is `EntryChoiceKind::Parity` (not `OddOrEven`) to
  match `EntryChoice::Parity`, like the other kind/answer pairs. Offers are
  "Choose odd" then "Choose even".
- `TargetClause(n)` now yields every legal player slot of the clause in
  APNAP order instead of the first one. Every earlier caller used a
  one-player clause, so their behavior is unchanged.

## Slice 7 (26 composing cards, ledger)

- Uncover the Moon-Letters offers a two-mode choice at resolution. Accepting
  draws X and discards two even at X = 0. CR 118.12 and the ruling for Sanctum
  of Calm Waters establish the zero-draw case.
- Desolation of Smaug adds its four mana as four sequential one-color
  choices (`Effect::Repeat` of `Effect::one_mana_of_any_color`), not one
  70-mode choice. The TLA helper moved to that state constructor.
- `token.bear_2_2_g` uses the C15 Bear token printing the plan named; it is
  not verified as the earliest 2/2 green Bear token printing.
- The hob ledger records implementation for this Task's 48 cards only. The
  41 HOB 2 cards merged from main still have no `implementation` rows; that
  belongs to MTG-706's ledger pass.
- Untested edges: a countered Queen of Dale recruit under Necrodominance,
  Uncover's mana-spent reading under a cost reduction or free cast, and the
  Goblin-town/Iron Hills/Lake-town/Elvenking's Halls sacrifice targets (only
  Mirkwood's is directed; all five share `hob_tapped_dual`).

## Concept review 1

- Finding 1 (one-color mana has two restriction fields) is recommended as a
  separate Task because the fold moves chosen-type cards' learning tokens.
  `ship-review` decides whether to file it.
- `.lf/scratch/plan.md` is MTG-706's plan from `main`; this Task's plan stays
  in `scratch/plan.md`.

## Pass 8

- `trigger_descriptions_fill_one_template_per_event` expected "a Goblin or
  Orc you control" but the shared predicate renderer has always written a
  subtype alternation as "(Goblin or Orc) permanent" for the 12 cards that
  use it. The test now matches the renderer; dropping the parentheses and
  the "permanent" noun would move those cards' LLM text and is left for a
  text-polish pass.

## MTG-711 Slice 1 (Vivi Ornitier)

- Built `Effect::AddManaCombination { amount, colors }` as a finalized modal
  output (X+1 explicit splits for two colors) instead of the planned
  `ManaChoices::Combination` / sequential `Decision::ManaCombination`. It
  reuses payment feasibility, labels, replay and observation unchanged and
  adds no new decision kind. Reversible: card-perf can swap in the bounded
  decision if `vivi-high-power-payment` shows cost. Dropped the planned
  `restriction` field; no card needs it.

## MTG-711 Slice 2 (Y'shtola Rhul, Genji Glove)

- Kept one owner for the per-turn counts: the active player's
  `PlayerTurnHistory.{combat_phases, end_steps}` instead of also adding
  `TurnState.{combat_phases_this_turn, end_steps_this_turn}`. Only the active
  player's turn has phases, and the history struct already feeds the hash,
  observation and turn reset.
- `additional_end_steps` is `u32` (not `u8`) to match the other counts and
  `ScheduleView`; `TurnState` size growth is within padding-insensitive
  ceilings (engine lib tests passed).

## MTG-711 Slice 3 (Balthier and Fran)

- Crew provenance reads through `TriggerSubject::CrewedByThis { predicate }`,
  not the planned `SourceRelation::CrewedBySourceThisTurn`.
  `SourceRelation::matches` never sees the candidate's object identity, and
  threading one through every predicate reader would touch layers, card-only
  matching and spells for a question only trigger subjects ask. The sibling
  `TriggerSubject::CreatureDamagedByThis` already reads turn history against
  the exact source. Reversible: promote to a `SourceRelation` if a static or
  target ever asks "crewed by this".
- The observation carries the relation per crewer permanent
  (`PermanentData.crewed_vehicles`, mirroring `damaged_permanents`) rather
  than a top-level `Observation.crewed_this_turn`; v11 relation kind 12
  encodes it beside kind 11.
- The countered-crew case (CR 702.122d) holds by construction (recorded at
  activation commit) and has no directed test: no catalog card counters an
  activated ability cheaply in the FIN fixtures. Fold into Slice 7 if one
  is available.

## Slice 4 (Cargo Ship, Freya Crescent)

- `scripts/refresh_card_fixture.py` hardcodes a personal contact address in its
  Scryfall User-Agent, so this headless run did not execute it. The three
  missing `scryfall_cards.json` entries were fetched with a generic client name
  and inserted with the script's field set. Whether the script should read its
  contact from an environment variable is open.
- "Spend this mana only to cast an Equipment spell" uses the existing
  `CastSubtype("Equipment")`; "an artifact spell" uses
  `CastSpell(CardPredicate::card_type(Artifact))`, matching Powerstone-era
  precedent rather than adding `CastCardType`.

## Slice 5 (Blitzball)

- The damage-time snapshot is an `ObjectLki` (`snapshot_current_permanent`)
  in `TurnState.combat_hit_sources`, not a bare `Arc<Characteristics>`: the
  departed-object predicate matcher (`matches_departure`) already reads LKI,
  so "legendary creature as it dealt damage" reuses one matcher. One snapshot
  per distinct (player, appearance-as-it-was); cleared each turn; hashed in
  `CanonicalTurn` and pinned in `interchangeable.rs`. It is a plain `Vec`
  on `TurnState`, not a separate boxed field: empty vectors do not allocate.
- Observation: `PlayerData.combat_damage_sources: Vec<(Option<i32>, bool)>`
  on the damaged player (registry key, none face down; legendary then),
  encoded as fact kind 23 `combat_damage_source` on the player row
  (`source_definition`, `value`), not the planned relation kind 13: relation
  rows have no legendary column, while fact rows join a player and a
  definition already. `earlier_archive_layout` strips the kind with the other
  unreleased FIN additions. Live sources also keep their per-permanent
  `combat_damage_to_players`.
- Not built as directed cases: prevented combat damage (holds by
  construction: the snapshot is taken only where damage is dealt) and a
  nonlegendary attacker that later becomes legendary (no FIN-cohort effect
  grants legendary). Fold into Slice 7 cross-card checks if a card allows it.

- Slice 7: `boosters.tsv` and FIN rows in `reprints.tsv` are still missing for every MTG-711 card (Slices 1–7 never added them; only `ogw.wastes` gained its reprints row, by hand from Scryfall's prints search). The guide's path is `scripts/cards/refresh_printings.py` with a Scryfall Default Cards bulk file after the extension rebuild; it rewrites both files from current Scryfall data, so it can also move unrelated rows. Left for the handoff/review pass to run with the bulk download rather than hand-writing 44 booster rows here.

## Sync onto main (2026-12-05, headless)

- Conflicts were only in the shared `.lf/scratch/` pages; kept this branch's copies, as the earlier `0c91f792e4` restore did. MTG-711's plan lives in `scratch/plan.md`.
- Slice 7a's `fin.rs` did not compile at `aae87f83f8` (`CardTypes::contains`); fixed to `is_artifact()`. With it compiling, three `artifacts_and_towns` tests fail identically before and after the merge: Capital City and Ring of the Lucii (`missing action` for the activated ability), Pupu UFO (`Treno, Dark City not found`). Next implement pass owns them.

- Slice 7b printings: ran `scripts/cards/refresh_printings.py` with Scryfall Default Cards `default-cards-20261205100631.jsonl.gz` after the extension rebuild. Kept only the `fin.*`/`ogw.*` rows (44 booster rows, 7 reprint rows). The same refresh also rewrote unrelated rows from Scryfall drift (dom/mid/one/rav cards gaining `dbl`/`inr`/`mid` booster sets, `pfra` promo reprints across FRA, `lea.sol_ring`/`eve.bloom_tender` new printings); those were left out to keep this Task scoped. A repo-wide printings refresh can pick them up.
