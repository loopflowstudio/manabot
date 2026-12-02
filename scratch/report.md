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

GitHub's Linux test build exceeded the inline `Game` ceiling. Capturing
games now allocate the capture payload separately, keeping the existing size
assertion. The world-pool test needed Ragnarok's new definition ID, 31 rows
later after adding 27 cards and four tokens. The x86_64 Linux engine test
build cross-check passed. The rebuilt CPython 3.13 wheel passed 25 checks
covering statistics, exposure replay, catalog identity and Academy recovery.

The first paired Engine Budget run matched every replay digest. Its slowest
search reply took 1.887 s against a 1.865 s limit. The catalog-kind change
on main also missed that same timing check at 1.854 s against 1.849 s.
After the footprint fix, Linux Rust and simulation CI passed. Engine
Budget again matched every digest and missed only the worst-reply limit
(1.876 s against 1.857 s). Priority and resolution cast offers now reuse
the same evaluated cast prohibitions throughout each decision. All 30
selected debug casting and semantic replay tests passed. Seventeen Python
checks passed on the rebuilt wheel, including authored authority, parity,
choice navigation and the pinned pilot. The public API matched its snapshot.

## Search budget investigation

GitHub's release run at `11335678a` matched all existing digests and missed
only the worst-reply check, at 1.882 s against a 1.863 s limit. Total search
was 69.345 s against 63.555 s for the recorded reference on this Intel Xeon
6975P-C runner. [Engine Budget job](https://github.com/loopflowstudio/manabot/actions/runs/46811026854/job/143221087986)

On the Apple M4 Max, a release run at `11335678a` used 95.70 s of process CPU
against 95.95 s at the PR base `ea3c1fffa`. The same runs took 165.26 s and
256.44 s of wall time, respectively, and reported 74,255 and 99,248
involuntary context switches. Both matched the committed workload and
digests. The CPU figures show similar search cost. The shared host's
scheduling makes those wall times unsuitable for attributing the CI failure.

In a release profile of the pre-fix head, cast offers built choices twice and
computed the same effective cost twice. The profile showed smaller costs in
library visibility and blocker checks. Commit `921686cfe` streams the admitted
cast choices and reuses their cost when checking payment. It skips the library
cast candidate without a source granting that route, reuses the layered board
for block eligibility and restrictions, and saves each public top reveal
without repeating the decklist scan. The 28 focused Rust tests passed,
including the ledger guard, cast routes, Void Winnower, menace and grouped
blocks, replay handoff, and the new Melek test for both draws and an ordinary
hidden library.

The post-fix release build passed the full local Engine Budget comparison
against `b612847b7`, using the script's candidate/reference/reference/candidate
order. All four runs had 20,608 search simulations across the three seeds,
119,453 headless steps, and matching search and step digests.

| Check | Reference | `921686cfe` |
| --- | ---: | ---: |
| Total Search-64 replies | 145.015 s | 96.593 s |
| Worst reply | 4.300 s | 4.682 s |
| Headless step throughput | 21,406.1/s | 24,143.7/s |

The worst reply was within the 4.730 s limit. Shared-host scheduling still
varied across these samples. The published Linux gate will confirm performance
on the CI runner.

## Pass 9 library exposure and predicate checks

The preceding sync integrated `8a44f87b9` at `7cb033f69`. The CR 608.2j
test uses a `none_of` color predicate, and the layered cast index retains
each prohibition's source. The new X-announcement test uses a chosen-color
exclusion inside the prohibition and exercises offer calculation and
submission. That path now keeps an owned board handle so the match can
read the prohibition's source.

CR 401.6 renews a re-exposed top in place before building offers. The
remembered printing, physical card and rank survive. The tests compare
exact forks, overlapping public grants, a controller-only look and
consecutive draws of different copies of the same printing. The CR 401.5
witness gives Darksteel Colossus a sacrifice-for-mana ability. Its printed
replacement changes the top during activation, and the test checks both
viewers before and after the mana choice.

Both CR 601.3e casts reach the stack from the library with the permitted
face. Melek's trigger still goes on the stack, and both cases expose the next
card after payment. The first debug run found fixture setup errors in two
new tests. The final debug checks passed 709 tests across the rules, card,
catalog, observability and semantic replay binaries, plus seven focused BFZ
tests. The rules run confirmed all 278 ledger entries. All 14 frozen
semantic cases reproduced their recorded digests.

The rebuilt CPython 3.13 wheel passed the pinned pilot and public API
checks. All 31 selected Python tests passed, including Academy fixtures,
authored authority, and live/headless/replay parity. The fixture refresh
reproduced the pinned decisions and digests. The choice-navigation writer
generated fresh match IDs and their frame hashes, so the existing fixture
was retained. The current conformance receipts still verify. The x86_64
Linux engine cross-check passed. Engine Budget remains with published
Linux CI.

## Pass 10 rules operations

The Yue and Melek regression confirms that Altar's Reap reaches the
`SpellCast` event before the changed library top is revealed. The new
top stays hidden and sampleable while the cast is suspended. The tests
also check rejected selections, nested mana fees, exact forks and the
canonical concealment state. The previous overlap and consecutive-draw
cases still pass.

Void Winnower's blocking restriction appears in Academy with its source
and matches the native blocker offers for both seats. Vampire Interloper,
Vampire Soulcaller and the Rat token now express their restriction through
the same scoped rule (MTG-649). The pinned pilot replay and policy
probabilities passed before and after the migration with the existing
checkpoint and recording.

The Carth regression locks a signed loyalty cost, including zero, alongside
other loyalty-counter costs. Losing Carth or changing its controller after
locking leaves the paid symbol and activation event consistent. Maro reads
the same hand size in hand and on the battlefield. The Legend of Kyoshi's
resolution test still reads it when earthbending.

The final debug run passed 153 focused tests, including the ledger guard,
rule and card regressions, observability, match hashing and semantic
conformance. The directed Vampire Soulcaller and Redcap Gutter-Dweller tests
also passed. The first run exposed test setup mistakes in the block walk,
the sampling seat and the pending activation payment. The three migrated
definitions changed the content digest. The active semantic evidence kept all
14 outcomes and command counts across 3,161 commands. The refreshed authored
authority kept all 174 commands, and live, headless and replay parity checked
1,050 viewer projections. Earlier receipts retain their original bytes.

The rebuilt CPython 3.13 extension passed 31 Python tests, including the
pinned pilot, Academy openings, authored authority and parity. The public
API and 11 Academy badge tests passed.

The local release Search-64 run matched all three committed baseline digests,
with 20,608 simulations and zero cap hits. It used 37.75 seconds of process
CPU, with 37.752 seconds of timed replies and a 1.024-second worst reply.
The retained Apple M4 Max reference runs at `b612847b7` used 74.98 and
86.22 seconds of process CPU on this workload. The reference runs were
collected earlier under heavier host contention, so this comparison does
not isolate a speedup. The published Linux Engine Budget remains the timing
gate.

## Pass 11 mana and loyalty costs

Melek reveals the new top to both seats before the standalone mana choice.
When that ability pays for Prophetic Prism, the top stays hidden through
the inner choice and appears at the Prism's own choice. During Sorin's
Thirst payment it stays hidden until the spell is cast. Determinization
and exact-world materialization preserve the visible object and can
resample it while concealed. Exact forks match both viewer projections
and the canonical state.

Carth's modifier and same-source loyalty costs now form one signed payment.
The `[-3]` case removes one counter and leaves Way of the Mind Sculptor
below its draw threshold. The `[-1]` case can activate at one loyalty and
pay zero. The `[-X]` case offers the upper bound from the combined cost.
The locked amount survives Carth leaving or changing control and reaches
the stack record and the loyalty-activation event.

All 27 directed debug nextest checks passed, including the ledger guard,
fixed-tap bonus choices and all 14 frozen semantic replay digests.
The rebuilt CPython 3.13 extension passed nine directed Python checks,
including the pinned pilot, Academy navigation and loyalty offers, and
authored authority and parity. The public API snapshot matched. All four
Academy play demos replayed to their pinned decisions and digests, so the
existing fixtures and receipts still verify. Linux Engine Budget remains
with published CI.

## Pass 12 revealed library identities

Bribery now retires Melek's revealed object at the shuffle. The five-card
witness covers seed 2, where the physical card returns to the top, and seed
3, where it stays lower in the library. Both viewers see the current top.
Restoring the pre-shuffle snapshot recovers the original object and position
knowledge. The exact fork records one new reveal, rejects the spent Command,
and offers the fresh object for a library cast when the instant returns.
Sampling the searched library preserves its objects and creates zero
reveal events.

Scry and Surveil keep the original exposed object through partial choices
and publish the new top once the final placement commits. The grouped
submission and manual steps produce the same witness. The Darksteel
Colossus cost case retires the old library object during an enclosing cast.
The top stays hidden through payment and reveals once the spell is cast.

The 42 focused debug checks passed across the ledger, decision groups, cards
and frozen replays. All 14 semantic cases matched their recorded digests.
The first test run corrected the Bribery fixture's returning seed and used
a Scry spell with an ordinary mana cost. Formatting passed for the changed
Rust files, and the workspace-wide format check reported earlier drift in
untouched files.

The rebuilt CPython 3.13 extension passed all 18 selected Python tests,
including the pinned pilot, Academy navigation, grouped ordering over the
WebSocket, and authored authority and parity. The parity replay retained
174 Commands per surface and 1,050 viewer checks. All four Academy play
demos reached their pinned revisions, digests and decisions. The public
API snapshot matched. Linux Engine Budget remains with published CI.

The historical public-commitment verifier still expects authority digest
`39ec3796…`, while its input already hashed to `48f7a851…` at Pass 12's
starting commit `27ead93ca`. Verification exits before replaying any
Commands. The historical receipt stays at its recording revision.

## Compression after Pass 12

At `7e5fa966f`, all 16 focused debug tests passed. They exercised public
and private library tops, pile choices, chosen and random ordering, hidden
world sampling, resuming payment after bonus mana, and locked loyalty costs.
All seven edited Rust files passed their formatting check.

## Second QA and publication

At `2ce7ad55d`, the full debug Rust workspace passed 2,701 tests after
the fixes for root inspection slots and the Hakoda fixture. The ledger
guard, all 115 casting-profile and text-observation tests, and the public
API check passed after syncing with GitHub `main` at `8a44f87b9`.
The Academy browser walkthrough reached turn 38 and resumed the game in
a fresh browser. [QA walkthrough](qa.page.html)

The release Engine Budget comparison at `5cbf69c3c` passed every throughput
and digest check. CI for `2ce7ad55d` was still running at publication.
[Passing Engine Budget run](https://github.com/loopflowstudio/manabot/actions/runs/46835933103/job/143304351939)

During an announcement, a changed library top stays hidden until the
operation commits. It then becomes visible if a rule grants access. Rules
shuffles retire appearances revealed by a standing library-top effect,
and ordered placements retire those appearances when they change rank.
Retiring appearances revealed by the resolving instruction itself is
deferred, as documented in the plan.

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
