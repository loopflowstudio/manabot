# Comprehensive Rules examples

## Coverage

| Scope | Tested | Bug | Needs | Out of scope | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 278 examples | 43 | 3 | 32 | 56 | 144 |
| 83 examples in the core sections | 43 | 3 | 32 | 5 | 0 |

## Pass 1 first runs

The November 6, 2026 Wizards edition and the ledger have the same 278
(rule, ordinal) keys in the same order.

| Example | First failure |
| --- | --- |
| 510.1c #1 | The fixture assumed a blocker declaration order. It now submits both blocks in the offered order. |
| 601.2c #1 | The engine offered a cast with one legal creature for a clause requiring two distinct creatures. Cast admission now checks the clause's minimum. |
| 603.2c #1 and 603.10a #1 | The fixture tried to pass priority while paying generic mana. It now finishes payment before passing. |
| 603.8 #1 | The fixture helper put a second Forest into hand. It now plays the sole card already in hand. The corrected run exposed an engine bug. Stabilization missed transient emptiness during discard then draw. The faithful test is ignored under MTG-611. |
| 605.2 #1 | The fixture left the zero-mana output pending. It now takes that output before checking the tapped source. |
| 608.2d #1 | The fixture tried to pass priority while paying generic mana. It now finishes payment before passing. |

The ledger guard also rejected a mechanic field left behind when the
603.8 row was converted to a test reference. The field was removed.

The 16 active rules examples and the ledger guard passed against the final
engine in debug nextest. All five existing-card examples passed their first
debug nextest run. The adjacent casting checks passed with the cast admission
fix. Full acceptance and the Python extension refresh are scheduled for Pass 4.

The guard rejected a `tested` reference after its source acquired the
`#[ignore]` marker. The synchronized ledger row is `bug`.

| Scope | Tested | Bug | Needs | Out of scope | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 278 examples | 21 | 1 | 30 | 56 | 170 |
| 83 examples in the core sections | 21 | 1 | 30 | 5 | 26 |

## Pass 2 first runs

Nine of the ten new rules examples passed on their first executable run.

| Check | First failure and disposition |
| --- | --- |
| 111.4 #1 | Dwarven Reinforcements created two Dwarf Berserkers with the right subtypes. Their in-game names lacked the Token suffix. The faithful test is ignored under [MTG-612](https://linear.app/loopflow/issue/MTG-612/derive-unnamed-token-names-under-cr-1114). |
| Disa's graveyard trigger | The scenario moved a card and stopped while the trigger was queued. It now steps through trigger placement and resolution, and checks that neither an opponent's graveyard arrival nor a departure from the battlefield queues the trigger. |
| Scryfall conformance | The fixture selection included the Tarmogoyf token row and omitted Sorin's Thirst. The fixture now contains exactly the 12 new real cards. |

Viridian Joiner's immediate mana output reads the source's current power and
can produce zero. Chameleon Colossus checks the power at resolution before
applying its bonus. Disa's nonbattlefield graveyard trigger uses an optional
source-zone exclusion. Tarmogoyf and its named token share one definition of
their Oracle characteristics.

| Scope | Tested | Bug | Needs | Out of scope | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 278 examples | 30 | 2 | 30 | 56 | 160 |
| 83 examples in the core sections | 30 | 2 | 30 | 5 | 16 |

The final focused debug nextest run passed all 26 selected checks, including
the nine active new examples, Disa's graveyard trigger, the ledger guard,
Scryfall conformance and printing checks, and the trigger and token
observability guards. The Python rebuild, downstream fixture refreshes and
full acceptance remain scheduled for Pass 4.

## Pass 3 first runs

| Check | First failure and disposition |
| --- | --- |
| 111.12 #1 | Mimic Vat moved the new imprint to exile, but checked the discard-specific binding before returning the old imprint. It now checks the move binding and schedules an end-step trigger only when a token was created. |
| 601.3a #1 | The fixture expected X of 1 and 3. Its pool could also pay X of 5 by spending green mana on generic cost. The test now checks all three odd values. |
| 704.4 #1 | Maro survived and had 7 toughness after the draw. The transient empty hand failed to queue a state trigger. The full scenario is ignored under the same [MTG-611](https://linear.app/loopflow/issue/MTG-611/detect-state-triggers-during-resolution-under-cr-6038) as CR 603.8 #1, and Maro's survival has an active check. |
| Dryad Arbor | The definition had the Forest subtype but no intrinsic mana registration. It now declares the same green mana output as Forest. |
| Trigger observability | The runtime catalog lacked symbols for the generic block and cycle triggers. The runtime vocabulary now supplies them. |

Worms of the Earth's upkeep ability requires an ordered optional payment that
can offer two land sacrifices, damage or passing. The two examples that
depend on Worms, CR 101.2 #1 and CR 608.3e #1, remain `needs` for that choice
and the land prohibitions. Dryad Arbor has a complete definition and a
directed land-play test.

Hand-size changes have their own layer-cache revision. The existing inline
`Game` limit required moving diagnostic card identities to an optional
shared allocation. The capture regression check passed with that storage.

Pass 3 adds 15 real cards and brings the Task total to 27. The Scryfall
shell fixture includes all 27. Printing tables, the Python extension,
Academy openings and active conformance receipts are scheduled for Pass 4.

The final debug nextest integration run passed all 22 selected checks,
including the 13 active new examples, ledger, Scryfall conformance and
observability. Carth's test also checks that losing planeswalker type leaves
the printed loyalty cost in effect. The earlier focused run passed both
blocker-solver comparisons and the capture regression check. Formatting
passed for the changed Rust files.

## Pass 4 consumer checks

The focused debug run passed 65 tests, including all 43 active ledger
scenarios, the 278-row guard, and Scryfall, printing and observability checks.

The CPython 3.13 release wheel loaded all 1,164 eligible printing IDs.
The 27 new real-card fixture rows match their registered Scryfall printings.
Python Constructed and Limited both read Dryad Arbor's Time Spiral
Remastered printing, and Constructed admitted Disa in Modern Horizons 3
Commander.

All four Academy demos opened at their pinned decisions. The 22 Academy
demo and navigation checks passed. The pinned pilot and four
record-vocabulary tests passed, and the public API matched its snapshot.

The semantic corpus recorded 14 lockstep cases, 3,161 commands and 15
Phase matrix rows. The case lengths and outcome categories match the prior
recording, and all 20 semantic conformance tests passed. The authored match
replayed the same 174 choices and winner across Academy, headless play and
canonical replay, with 1,050 viewer projection checks and no divergence.
All eight authored authority and parity tests passed.

Clippy exposed two issues in the added source. Both mana-value readers now
use `is_multiple_of`, and the printed ability predicate lives in the
existing `PrintedCharacteristics` implementation. The final wheel passed
Void Winnower's X choices and blocker restrictions, Muraganda Petroglyphs'
ability check, the pinned pilot and the public API check. The final parity
run reproduced the recorded tape and refreshed the three Rust source hashes.
Workspace Clippy reports existing diagnostics, including the empty range in
`Game::activation_x_bounds` from `8904bf12a`. All workspace rustfmt
hunks were present at the branch base. The remaining Rust suites and the
paired Engine Budget stay with CI.

## Pass 5 as-built review

The completed blocker declaration supplies one occurrence for plain
`becomes blocked` and one per blocker for `becomes blocked by a creature`.
The directed regression checks the occurrence count and its bound permanents.
Wall of Tears and the recoloring example keep their per-object form and
serialized trigger conditions.

Observation, known-library facts and hidden-world sampling now share the
same library-top visibility predicate. Ability absence exhaustively accounts
for the layered, printed and retained battlefield fields. The ledger guard
directs contributors to mark a row `tested` when they remove its test's ignore.
Cycling still fires the card's own `YouCycleThis` ability. The unused generic
cycle action is retired from live learning vocabulary.

All 118 selected debug tests passed, including the ledger, combat and cycling
scenarios, Stronghold, Future Sight, and the observability witnesses. The
private library-top casting regression also passed. The semantic-kernel
recorder reproduced all 14 cases, 3,161 commands and 15 Phase rows byte for byte.

The rebuilt CPython 3.13 wheel passed 18 checks covering the pinned pilot,
record vocabulary and private library facts. The public API matched its
snapshot. A direct smoke check confirmed that both public reveals and
private looks agree across viewer rows, stored knowledge and sampled worlds.

The authored-match authority matched its receipt. Parity reproduced 174
commands and 1,050 viewer projections and refreshed the receipt's source
hashes. The wheel and parity receipt use the source from `95a7841ba`, which
precedes the equivalent one-line Clippy cleanup in `129d638a9`.

Scoped Clippy reported no diagnostics on edited lines after the cleanup.
The check suppressed the existing reversed-empty-range lint in
`Game::activation_x_bounds`. Full Rust suites and the paired Engine Budget
stay with CI.

## Pass 6 as-built review

`Blocks.attacker` and `BecomesBlocked.by` describe the other creature in
the assignment. A plain trigger binds its subject once per declaration.
A creature-qualified trigger binds each matching counterpart. Wall of Tears
remembers the attacker it blocked. The mirror regression checks both
`Blocks` bindings and rejects an attacker that fails the predicate. The
observability witnesses check when the counterpart fields reach learning
tokens, and the description tests check the four trigger forms.

The departed ability check reads the saved `has_no_abilities` flag directly.
`KeywordAction::Cycle` appeared only on this branch, so the historical
token list omits it.

The 119 focused rules, card, description and vocabulary tests passed. The
frozen replay smoke check initially detected the catalog digest change from
Wall of Tears' serialized predicate. The semantic recorder reproduced all
14 cases, 3,161 commands and 15 Phase rows with the same command counts and
outcomes. The catalog digest also enters the state hashes. After recording
the new hashes, the replay smoke check passed.

The rebuilt CPython 3.13 extension passed all 14 pinned pilot and record
vocabulary checks. The public API matched its snapshot. The authored authority
reproduced the same 174 commands, offers, events and terminal projection.
Live, headless and replay parity matched all 1,050 viewer projections.
The checked parity receipt test passed. The receipts in `8904eb0ae` record
the catalog-bound state hashes and the updated source and authority digests.

Formatting passed on the edited Rust files. Workspace formatting still flags
existing differences in the FDN, FRA, RNA and USG card tests. Full suites and
the paired Engine Budget stay with CI.

## Pass 7 rules documentation

The nine rules entries now explain their semantics beside their definitions.
`Restriction::CantBlock` expresses who cannot block. The attacker-specific
`BlockRestriction::CantBlock` takes a nonempty predicate. The Vampire Interloper
comment points to the planned migration of the three empty-predicate definitions.

The debug `managym-state` build and formatting checks on the four edited Rust
files passed. Workspace formatting still reports existing differences in
other files. The Rust diff changes only comments, so the existing recordings
remain valid.

## Compression checks

All 23 distinct focused Rust checks passed, including the 278-row ledger
guard, both exhaustive blocker-solver comparisons, and the cast, activation,
delayed-trigger and library-knowledge regressions. Void Winnower's scenario
checked that its controller can cast the same even-cost creature it prohibits
for the opponent. Formatting passed for all edited Rust files.

## Publication checks

Synced against GitHub's `main` at `ea3c1fffa` to keep unpublished Wave
commits on local `main` out of the PR. The ledger's 278 rule and example
numbers match the November 6 Wizards edition in order. All 178 selected
debug nextest checks passed, including all 43 active examples, the ledger
guard, Scryfall, observability, and semantic conformance.

The rebuilt CPython 3.13 release wheel passed the pinned pilot, vocabulary,
authored-match authority and parity checks, and the public API check.
The semantic corpus and authored authority reproduced byte for byte.
Academy's initial run rejected stale opening hashes. The refresh replayed
the existing 205 demo Commands to the same four decisions. All five
navigation fixtures reached their original decisions with the same offers
and viewer projections.

The Lesson recovery test also needed a new plain-observation digest. Using
definition IDs from the previous catalog reproduced the previous digest
exactly.

## Proposed follow-on Tasks

The 32 `needs` rows name 31 distinct dependencies. A row that appears under
multiple mechanics can graduate once all of its dependencies are implemented.
These are proposals for the Task conversation.

| Proposed Task | Ledger mechanic | Example rows |
| --- | --- | --- |
| Lands and upkeep | `land-prohibitions` | 101.2 #1, 608.3e #1 |
| | `any-player-may-pay` | 101.2 #1, 608.3e #1 |
| | `additional-upkeep-steps` | 500.10 #1 |
| Mana production and payment | `dynamic-mana-abilities` | 106.5 #1, 106.6 #1, 106.7 #1 |
| | `phyrexian-mana` | 107.4f #1 |
| Alternative casts | `morph` | 118.12 #2, 601.3e #1 |
| | `bestow` | 601.3b #1 |
| | `retrace` | 111.4 #3 |
| Kicker choices and regeneration | `kicked-mode-selection` | 601.4 #1 |
| | `multi-kicker` | 607.2i #1 |
| | `regeneration` | 607.2i #1, 608.2b #2 |
| Draws and upkeep costs | `draw-replacement` | 118.11 #1 |
| | `non-mana-cumulative-upkeep` | 118.11 #1 |
| | `first-draw-reveal` | 603.11 #1 |
| Damage replacement | `wither` | 120.4d #1 |
| | `damage-prevention-shields` | 120.4d #1, 120.4d #2 |
| | `life-floor-replacement` | 120.4d #2 |
| Combat declarations | `coupled-attack-restrictions` | 508.1c #1, 508.1d #1 |
| | `shadow` | 509.1b #1 |
| Death and loss | `game-loss-replacement` | 400.6 #1, 704.7 #1 |
| | `undying` | 704.8 #1 |
| Object forms and their choices | `flip-cards` | 110.5c #1 |
| | `stack-continuous-effects` | 112.4 #1 |
| | `become-copy-effects` | 607.5a #1, 607.5a #2 |
| | `linked-entry-choices` | 607.5a #1, 607.5a #2 |
| Linked abilities across zones | `temporary-ability-copying` | 607.5 #1 |
| | `linked-exile-pools` | 607.5 #1 |
| | `haunt` | 113.6k #1 |
| Resolution choices and follow-up triggers | `arbitrary-count-targeting` | 608.2f #2 |
| | `resolution-target-ordering` | 608.2f #2 |
| | `embalm` | 603.12 #1 |

## MTG-611 pass 6 state-check cost

`bench_states tome-draws ogre-draws --sizes 1,4,8,16 --layers step:resolve`
in release on the shared M-series laptop, three runs of each binary (each row
the median of three timings). Ancestral Recall resolving checks state
triggers seven times (three draws plus completed batches). Milliseconds per
resolve, fastest run (range):

| board | before filter | after filter |
| --- | --- | --- |
| 1 Tome | 0.037 (0.037–0.043) | 0.015 (0.015–0.050) |
| 16 Tomes | 0.090 (0.090–0.108) | 0.030 (0.030–0.077) |
| 1 Ogre (control) | 0.021 (0.021–0.024) | 0.010 (0.010–0.034) |
| 16 Ogres (control) | 0.029 (0.029–0.034) | 0.013 (0.013–0.036) |

The machine was shared and the runs are noisy; the control moved too, so
compare within a run. 16 Tomes cost 3.1× the 16-Ogre control before
the filter and 1.9–2.2× after. The remaining Tome overhead is the trigger-index
rebuild after each draw (the draw's `turn.history` write bumps
`characteristics`), which the filter does not avoid; the index build is
linear in sources. A tracked turn-history read would remove it; not worth it
at these sizes. Engine Budget's paired CI run is the trustworthy number.

Focused debug nextest (CR 603/704.4, state triggers, resolution tests):
148/148. Dark Depths and Mazemind Tome card tests: 5/5.

## MTG-611 pass 9 authored-match parity

The parity check diverged at revision 138: South Pole Voyager's payment
offered two Forest taps where the recording offered one. Forest 109 (the
land Badgermole Cub earthbent, which died and returned) was named by a
departed spell's last known information. Resolving triggered abilities now
stay on the stack until their resolution ends, so a trigger that removed its
context spell during its own resolution kept that spell's copiable values,
and nothing ever cleared them. Their payment receipt and targets kept naming
the tapped Forest and two creatures, so the interchangeable-object census
stopped folding them for the rest of the game. The copiable values now last
only while a waiting or stacked trigger names the spell (`bd8ea063e`;
Cackling Prowler's ward test checks it and fails without the change).

After the fix, all 174 recorded Commands replay with the same actors, offer
counts and semantic events to the same winner and terminal state. Five
digests differ, each the suspended state before a Look and Select or Scry
decision (revisions 23, 52, 65, 70, 89); decisions 66 and 71 also encounter
the resolving ability's program. The `cr-examples-announcement` authority and
parity receipts stay as recorded; `state-triggers` receipts record the current
engine (`2d2b05049`). Live, headless and replay parity matched all 1,050
viewer projections, and the presentation hashes are unchanged. A rejected
live Command now raises a divergence carrying the server's message instead
of `KeyError: 'status'`.

The semantic-kernel corpus also drifted: ten of 14 case traces differ, with
the same 3,161 commands, outcomes and final state hashes.
`evidence-state-triggers.json` records them; all 20 conformance tests pass in
debug. Authored authority, parity (5) and Learn evidence (8) tests pass after
one extension rebuild.

## MTG-611 pass 9 state-check cost

`bench_states tome-draws ogre-draws --sizes 1,4,8,16 --layers step:resolve`,
release with `--features benchmark`, three runs of one binary on the shared
laptop. Both states run in each invocation. Milliseconds per resolve, range
over the three runs:

| board | Tome | Ogre (control) | ratio |
| --- | --- | --- | --- |
| 1 | 0.0142–0.0154 | 0.0094 | 1.5–1.6× |
| 4 | 0.0167–0.0171 | 0.0103–0.0105 | 1.6× |
| 8 | 0.0181–0.0185 | 0.0111–0.0113 | 1.6× |
| 16 | 0.0291–0.0299 | 0.0136–0.0137 | 2.1–2.2× |

The runs agree to within a few percent. The 16-Tome overhead is unchanged
from pass 6 (1.9–2.2×): both states report seven board evaluations per
resolve, so deferring checks to the end of each draw did not reduce the
trigger-index rebuilds that dominate. Trigger-index invalidation is left as
it is; Engine Budget's CI run gates the general cost.

## MTG-611 pass 12 state-check cost and release checks

Same bench as pass 9 (`bench_states tome-draws ogre-draws --sizes 1,4,8,16
--layers step:resolve`, release `--features benchmark`, three runs of one
binary at `6394529b0`, shared laptop at load ~14). This build includes pass
10's mana-production state check, but this workload resolves Ancestral Recall
and produces no mana, so the check is not exercised here. Engine Budget's run
covers mana. Milliseconds per resolve, range over the three runs:

| board | Tome | Ogre (control) | ratio |
| --- | --- | --- | --- |
| 1 | 0.0124–0.0135 | 0.0083–0.0091 | 1.5× |
| 4 | 0.0133–0.0139 | 0.0090–0.0091 | 1.5× |
| 8 | 0.0161–0.0166 | 0.0100–0.0101 | 1.6× |
| 16 | 0.0263–0.0271 | 0.0120–0.0122 | 2.2× |

The ratios match pass 9's (1.5–2.2×), and each state still reports seven
board evaluations per resolve. Digest `b1ece02a…` was the same in every run.

After one extension rebuild (`.so` replaced atomically), pinned pilot (zero
drift), effect-execution input, text observation (`is_copy`, stop-mode
labels), named-search recovery, catalog naming and authored-match parity
pass: 143/143.
