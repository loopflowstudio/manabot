# MTG-589 Comprehensive Rules examples report

MTG-588's first runs, consumer checks, compression checks, publication checks
and follow-on grouping are recorded at `7873b46a9:scratch/report.md` (PR #684).
The publication checks cover the Linux `Game` size fix, Academy fixture
refresh, and paired Engine Budget timing result for MTG-588. Its QA run used
MTG-588's ledger statuses. The QA page is at `7873b46a9:scratch/qa.page.html`.

MTG-588's second QA and publication checks are recorded at
`0a3dd1f95:scratch/report.md`. They include the root library inspection
slot fix, the Hakoda fixture correction, and the turn-38 Academy reconnect.
That report also records when a changed library top becomes visible during
an announcement and which revealed appearances a shuffle retires.

## Ledger baseline from MTG-588

| Scope | Tested | Bug | Needs | Out of scope | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 278 examples | 43 | 3 | 32 | 56 | 144 |
| 144 examples for MTG-589 | 0 | 0 | 0 | 0 | 144 |

## Pass 1 first runs

The preceding sync had no Pass 1 test results. Pass 1 classified the 144
rows that MTG-588 left open. The three inherited known bugs now use
`tested` with their existing Task IDs on the ignored tests.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 84 | 138 | 56 |
| 144 examples for MTG-589 | 38 | 106 | 0 |

CR 609.2 #1 now records `spell-cost-increases`. The engine only models
reductions in casting prices. The pinned CR 701.67b example abbreviates
Spirit Water Revival's optional additional cost. The test elects to pay it
and checks all six waterbend taps against the real card's separate mana cost.

- CR 701.67b initially asked for a payment confirmation after the sixth tap.
  The engine commits a fully paid cost on that tap. The test checks the
  resulting stack receipt for three mana and six waterbend contributions.
- CR 724.5 #2 initially used two interchangeable Gray Ogres for different
  attack decisions. The test uses a Hill Giant for the creature that stays
  back, so both decisions are offered regardless of declaration order.

The normal card test binary was slow to compile under shared load. Local debug
nextest used the registered rules target and a temporary card test target
containing the nine exact test bodies and their shared scenario helpers.
The normal card test target and broad acceptance checks remain for CI and
Pass 4.

The first run passed 32 of 34 checks, including the ledger guard. Both
corrected tests passed the focused retry, bringing the pass to 33 scenario
tests and the guard. Three rules tests exceeded one second during the
contended nextest run and completed together in 0.32 seconds on a focused
timing check.

## Pass 2 first runs

The preceding sync added no test results. Pass 2 adds the planned debut
printings and their 21 ledger scenarios. Glasspool Shore is registered as the
land face of Glasspool Mimic. Chittering Host is registered as a meld result.

- The first two compiles found missing imports and a misplaced Glasspool
  Mimic catalog entry. Those were corrected before running the scenarios.
- Master Thief uses the same exact-source duration as other resolved continuous
  effects. The resolver checks that the controller still controls the source
  when the effect starts, and the recorded duration ends when control changes.
- Quicksilver Gargantuan exercises the fixed P/T copy exception. It omits the
  copied power/toughness CDA, so changing graveyard types changes Tarmogoyf's
  P/T and leaves the Gargantuan at 7/7.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 105 | 117 | 56 |
| 144 examples for MTG-589 | 59 | 85 | 0 |

The first executable run passed 30 of 32 checks, including the registered
ledger guard, the Scryfall shell check and nine offline Scryfall checks.
It used a temporary test target with the exact 21 scenario bodies.

- CR 713.8 #1 hit a fixture panic because a direct graveyard move has no
  retained caller for the melded cards' ordering choice. Meteor Golem's
  entry trigger reaches that choice. The retry exposed a missing trigger for
  the second card arriving. The engine now fires one death trigger and gives
  each physical card its own graveyard-arrival trigger.
- CR 701.24c #2 initially compared library order across the fixture move of
  Recoup into hand. The comparison now starts after Recoup resolves. Code
  inspection found that the old shuffle depended on a card reaching the
  library. The event batch now records the owner's shuffle before applying
  the zone move and executes it once when a replacement changes the destination.

The focused retries passed both corrected scenarios, the existing ordinary
Black Sun's Zenith shuffle scenario, four definition checks and three
observability checks. All 21 Pass 2 scenarios passed in debug across the
runs, each within 0.11 seconds. The normal card test binary, broader suites
and the consumer rebuild remain scheduled for Pass 4 and CI.

## Pass 3a first runs

The preceding sync added no test results. Pass 3a added Gravebane Zombie,
Howling Mine, Lobotomy and Splinter. CR 700.1 #1 uses the inherited
blocker-declaration witness, which already checks the trigger once per attacker
and once per blocker.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 109 | 113 | 56 |
| 144 examples for MTG-589 | 63 | 81 | 0 |

- CR 701.23b #1 verifies Splinter's graveyard match is required and branches
  on finding zero, one or two library copies. The same named-search decision
  serves bounded searches, which can still decline.
- CR 701.23c #1 verifies the caster can inspect the searched zones and then
  shuffles the library when Lobotomy has no name to match. A separate case
  verifies the chosen nonbasic card supplies the name.
- CR 701.24g #1 verifies both deaths in the same state-based batch with Black
  Sun's Zenith. Both replacements put cards in the library, the previously
  present cards change order, and Gravebane Zombie's top position remains
  public. The replacement is limited to departures from the battlefield.

The first compile exposed the missing library-end entry in the exact-reference
walker. The next compile found the Lobotomy test comparing a zone view with a
vector. The first executable run passed six checks and stopped at the ledger
guard because Urza's Destiny's test module had the wrong path attribute. After
fixing registration, the next run passed 12 of 15 checks. The two Lobotomy
fixtures needed exact mana to avoid a manual generic-payment choice before
resolution, and the exhaustive effect witness needed its count updated to
107. All three passed the focused retry.

All 21 selected checks passed across the runs. The suite used the registered
rules and Scryfall shell targets plus a temporary target with the exact card
test bodies and the normal observability and offline Scryfall modules. The
retry used debug builds with optimization disabled for the engine and card
crates under shared load. The normal card test target, the Python extension
rebuild and the pinned pilot remain in Pass 4 and CI. The pilot will check
the library redirect token rename, including its closing structure.

## Pass 3b first runs

The preceding sync added no test results. Pass 3b adds Fork, Emerald Charm,
Dawnglow Infusion, Frontline Heroism, Anointed Procession and Copy Artifact.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 113 | 109 | 56 |
| 144 examples for MTG-589 | 67 | 77 | 0 |

- CR 707.10 #1 keeps Emerald Charm's selected mode while Fork changes the
  copy's color and target. CR 707.10 #3 keeps Dawnglow Infusion's X and
  gives it zero mana spent. The inherited CR 707.10 #2 scenario checks that
  a copy of Fling still reads the sacrificed creature's last known power.
- CR 707.10e #1 offers the two newly created Soldiers and checks the
  outcome of choosing either. Frontline Heroism uses the same cast trigger
  vocabulary as other cards and the same object-selection decision as
  other effects. [Foundations release notes](https://magic.wizards.com/en/news/feature/foundations-release-notes)
- CR 707.9b #1 checks all three of Copy Artifact's types on the first copy
  and when a Clone copies it.

The first compiles caught a missing `Color` import and the payment receipt's
byte representation for each mana unit's color. The first executable run passed
19 of 20 checks. Scryfall shell conformance caught the Oracle wording for
Dawnglow Infusion. The retry passed shell conformance and the printed-ID
check after updating that wording and registering Frontline Heroism's
Soldier with no printed ID.

All 20 selected checks passed across the runs, including the four new
scenarios, Fling, Mirrorwing Dragon, the ledger guard, and the exhaustive
effect and trigger token checks. The run used debug nextest with the
registered rules and conformance targets and a temporary card target
with the same scenario bodies and shared helpers. The full card suite,
Python extension rebuild and pinned pilot remain for Pass 4 and CI.

## Pass 3c first runs

This pass adds The Ever-Changing 'Dane, Unstable Shapeshifter, Quirion
Elves, and Olivia Voldaren in their debut sets.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 117 | 105 | 56 |
| 144 examples for MTG-589 | 71 | 73 | 0 |

- CR 201.5b #3 activates the Dane twice. Each activation reads the paid
  sacrifice's last known values, and both copies use the same exact object.
- CR 707.4 #1 follows Giant Growth through an in-place copy and cleanup.
- CR 707.9a #1 gives Clone its own color choice and follows its inherited
  trigger through the next creature entry.
- CR 707.11 #1 resolves the copied Olivia activation after the Shapeshifter
  has become Spectral Sailor. The damage, Vampire subtype, and counter still
  resolve for the original targets and source.

The four scenarios and the ledger guard passed on the first run in the
registered split debug nextest targets. Set/test registration and unique
printing IDs then passed. The temporary shell fixture initially overwrote
Glasspool Mimic's existing face row with a raw two-faced printing. Giving the
committed fixture rows precedence fixed the overlay. Shell conformance and the
exhaustive effect-token witness passed on retry. The permanent catalog refresh,
Python extension rebuild, pinned pilot, and broad acceptance checks remain
for Pass 4 and CI.

## Pass 3d chained entry copies

The four debut definitions are Altered Ego, Essence of the Wild, Rusted
Sentinel, and Croaking Counterpart.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 120 | 102 | 56 |
| 144 examples for MTG-589 | 74 | 70 | 0 |

- CR 707.9e #1 gives Altered Ego three outcomes. A direct copy gets its X
  counters, declining Clone's new offer keeps those counters, and accepting
  that offer replaces them. The second prompt exercises the Command and fork
  contracts.
- CR 616.1f #2 uses Essence of the Wild to replace Rusted Sentinel before
  its tapped entry applies. Further tests cover competing copy replacements,
  face-down manifest costs and visibility, meld components, and the difference
  between intrinsic lore and the finality supplied by Esper Origins.
- CR 723.3c #1 follows the Frog token through an attack and casts its blue
  Jump. It also exercises the original spell's flashback and non-Frog target
  restriction. The pinned example calls Croaking Counterpart an instant.
  The card uses the sorcery timing of its printing.
  [Innistrad: Midnight Hunt release notes](https://magic.wizards.com/en/news/feature/innistrad-midnight-hunt-release-notes)

The first compile caught a stale `PendingEvent.copy_chosen` destructure in
the reference census. The census now reads the fields that hold object
references. The next compile caught two scenario assertions using the wrong
action and object-kind API names. A temporary Scryfall overlay includes the
verified debut rows while keeping the committed fixture's other rows
authoritative.

All 34 focused checks passed in debug nextest. These include the three CR
examples, six new regressions, the ledger guard, catalog registration,
Scryfall shell conformance with the temporary overlay, and effect and static
token coverage. The catalog refresh, semantic receipts, Python extension,
and pinned pilot remain in Pass 4.

## Pass 3e Werewolves and physical faces

The five debut definitions are Huntmaster of the Fells, Afflicted Deserter,
Delver of Secrets, Village Ironsmith, and Instigator Gang. Huntmaster creates
the 2/2 green Wolf linked from its Dark Ascension printing.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 126 | 96 | 56 |
| 144 examples for MTG-589 | 80 | 64 | 0 |

- CR 202.3b #1–#3 compares Ravager, Clone, and Insectile Aberration. Delver's
  optional reveal stays private on decline. Copied Insectile Aberration
  keeps its physical orientation, uses the copied mana value of zero, and
  restores Delver's printing on departure. The Huntmaster scenario also
  checks linked damage targets and the last-turn counts from both seats.
- CR 701.27c #1 keeps Village Ironsmith's pump through its transform to
  Ironfang and clears it at turn end. CR 701.27d #1 follows both Wildblood
  Pack and its Clone through turns with split and same-player casts.
- CR 707.8a #1 copies both sides of Afflicted Deserter. A back-face token
  enters without the transform trigger. Transforming into Werewolf
  Ransacker offers destruction after targeting and deals damage only after
  the artifact reaches a graveyard.

Keeping both turns' vectors inline tripped the existing `Game` size
assertion. The two turns now share one copy-on-write cast record. The first
compiles also found a missing import, a missing trigger-token witness, and a
test reading an optional name override. Shell conformance initially read a
stale Glasspool Mimic row from the temporary snapshot. Giving committed
fixture rows precedence fixed the overlay.

All 14 focused checks passed across the runs in the registered debug
targets. These include all six ledger scenarios, the Essence of the Wild
entry orientation regression, shell conformance, and the observation and
learning-token guards. The hash target exposed a stale activation fixture
from the retained-copy pass. After restoring its missing field, five
additional checks passed for hash sensitivity, deterministic traces,
activation serialization, current-turn cast order, and printing IDs.
Python files passed syntax checks. The permanent
fixture refresh, Python extension, pinned pilot, and semantic receipts
remain in Pass 4.

## MTG-588 split card targets

The first post-sync compile found that the False Demise, Otherworldly Journey,
and Mimic Vat tests could no longer import their meld setup from the EMN test
module. The four meld examples now use the same setup in
`managym-test-support`. All six focused checks passed: the four meld examples,
the 278-row ledger guard, and the catalog and test registration guard.

The sync through `7873b46a9` changed meld-result registration to require
`MeldResultDefinition`. The first post-sync build caught Chittering Host
still returning an `ObjectDefinition`. Converting its definition to the
new type restored the build, and the 278-row ledger guard passed in 0.353 s.

The sync through `11335678a` brings in MTG-588's reuse of evaluated cast
prohibitions for priority and resolution offers. The parent publication checks
and search timing measurements are in `11335678a:scratch/report.md` and
`11335678a:scratch/ship-review.page.html`.

The sync through `56d7463c6` brings in the cast offer, layered combat, and
library reveal changes from `921686cfe`. That revision matched the recorded
search and step digests and passed the local Engine Budget comparison. The
paired measurements and Linux runner results are in the parent report at
`56d7463c6:scratch/report.md` under “Search budget investigation.”

## Pass 3f Entry, layers, and attachments

Five debut definitions cover five examples. Lost Order of Jarkeld is 1/1
outside the battlefield and follows its chosen opponent's live creature
count on the battlefield (CR 208.2a). Arbiter of the Ideal's entrant
triggers an enchantment-entry ability and gains a manifestation counter
(CR 611.2e). Rune of Flight restores flying through Colossus Hammer and
keeps that grant when the Hammer is equipped again (CR 613.7a). Voice of
All token copies choose their own protection colors, including both
entrants when Doubling Season replaces the token creation (CR 614.12
and 616.1g).

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 131 | 91 | 56 |
| 144 examples for MTG-589 | 85 | 59 | 0 |

The first builds caught constructors missing the new optional move term,
the reference census and exhaustive observation mappings, and the fixture's
precombat step name. Chosen protection is resolved once in the layered view
that targeting, blocking, damage prevention, and observations share.

Voice of All initially chose blue, which correctly made it ineligible for
Rite of Replication. Both copy scenarios now choose black for the original.
Scryfall's keyword metadata omits Protection for the chosen-color wording.
The shell check now recognizes that wording in Oracle text.

All 15 focused Rust checks passed across the runs. They include the five
ledger scenarios, the direct Aura grant, shell conformance using the temporary
printing overlay, the ledger guard, and the observation and token guards.
The committed catalog refresh, v37 receipts, Python rebuild, pinned pilot,
and full acceptance checks remain in Pass 4.

## Pass 3g hand reveals and targeted shuffles

The three debut definitions are Telepathy, Silvergill Adept, and Loaming
Shaman.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 133 | 89 | 56 |
| 144 examples for MTG-589 | 87 | 57 | 0 |

- CR 701.20c #1 follows a hand shown by Telepathy through observation and
  determinization, then reveals a Merfolk already in that hand. The alternate
  branch pays mana without issuing an explicit reveal. Heartless Summoning
  verifies that the extra mana is included before cost reductions.
- CR 701.24d #1 targets the opponent, offers only their graveyard cards,
  and shuffles their library with or without a selected card.

The first Silvergill scenario used two interchangeable copies of the same
card. Brineborn Cutthroat gives the reveal a distinct identity. The Command
consumes the observation event increment, so the test checks the resulting
game event ledger. The effect witness count now includes the targeted
shuffle instruction.

Nine focused checks passed across the runs, including the ledger, learning
token and directed observability guards, and shell conformance using a
temporary Scryfall printing fixture. Naming and public piles continue in
Pass 3h. The committed catalog refresh, v37 receipts, Python rebuild, and
pinned pilot remain in Pass 4.

## Pass 3h artifact names and revealed piles

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 135 | 87 | 56 |
| 144 examples for MTG-589 | 89 | 55 | 0 |

- CR 201.4a #1 visits every Dispossess naming group and compares the offered
  catalog rows to the printed artifact names. Sol Ring is a legal choice.
  An Island made into an artifact on the battlefield supplies no choice.
  The search may stop with a Sol Ring still in the graveyard.
- CR 700.3c #1 checks that Fact or Fiction reveals the same ordered library
  prefix to both viewers and keeps it there while the opponent splits.
  Either choice moves the chosen pile into the owner's hand and the other
  pile into their graveyard, and the opponent remembers the chosen cards.

The first compile caught two exhaustive decision-group patterns missing the
visibility field. It also caught the inherited naming assertion passing an
optional name directly to the text matcher. The focused rerun passed both
scenarios, the private pile handoff, unrestricted naming, the ledger, and
the learning-token and observation guards.

Nine focused Rust checks passed on the final run, including Scryfall shell
conformance with the temporary printing fixture. Academy's three pile tests
and Svelte diagnostics passed. The Python-enabled Rust
engine type-checked. The artifact-mean and archive runtime checks are queued
for the Pass 4 rebuild with the full catalog, v37 receipts, and pinned pilot.

## Pass 3i crew, exhaust, and toughness

Pass 3h added two tested examples and deferred the Python runtime checks to
Pass 4. Pass 3i adds four debut card definitions and three ledger scenarios.

| Scope | Tested | Needs | Out of scope |
| --- | ---: | ---: | ---: |
| All 278 examples | 138 | 84 | 56 |
| 144 examples for MTG-589 | 92 | 52 | 0 |

- CR 208.3a #1 uses Veteran Motorist and Cultivator's Caravan. The crew
  contribution triggers while the Caravan is still an artifact. After the
  trigger resolves, the Caravan has a continuous effect and is still a
  noncreature. The crew ability makes it a 6/6 creature.
- CR 702.177b #1 spends both Elvish Refueler and Loot, the Pathfinder on a
  previous turn. On the next own turn Loot may be reused independently.
  Refueler's priority offer requires another payer. While the payment is open,
  both viewers see the begun exhaust activation and the payment offers
  Treasure. The case runs with manual and automatic mana payment.
- CR 702.184c #1 uses Tapestry Warden and Lumen-Class Frigate. Both viewers see
  the amount the Frigate will use with the contributor present or in the
  graveyard. Removing the Warden restores the power calculation. A separate
  combat test covers an unblocked Warden and a blocker with zero power.
  [Edge of Eternities release notes](https://magic.wizards.com/en/news/feature/edge-of-eternities-release-notes)

The first compile found an ambiguous integer conversion in the Refueler
definition. The next compile found the observation call site that reads spent
abilities. It keeps reporting historical uses, and native offers apply current
reuse permission. The public API snapshot now records the four additive
observation fields from Passes 3e, 3h, and 3i. The public API check, Ruff, and
Academy Svelte diagnostics passed.

The first exhaust witness expected automatic payment to stop at the Treasure
offer. Manual payment shows the offer. Automatic payment consumes the
Treasure before it returns priority. Both modes leave Loot untapped and
record one exhaust announcement. The initial Python wire fixture also
assumed the Bolt target was still on the battlefield. The revised fixture
uses the player history and previous-turn cast count for the round trip.

Twenty-one focused Rust checks passed across the card, rules, learning-token,
observation, and Scryfall shell targets. Five more passed across the
Experience, canonical replay, and Study schema targets. Python validated the
new optional wire fields. The schemas and Academy projector also picked up
the previous-turn cast count and the physical double-faced orientation from
Pass 3e.

The current crew payment closes as soon as the
required power is reached. The separate rules gap for additional voluntary
contributors is recorded in [questions](questions.md).

## Pass 4 catalog, receipts, and consumers

The ledger closes at 138 tested, 84 needs, and 56 out of scope across all
278 examples. MTG-589 accounts for 92 tested and 52 needs across its 144
examples. Three inherited tested rows still point to ignored witnesses
for MTG-611 and MTG-612.

The catalog adds 59 playable cards, Chittering Host as a meld result, six
back faces, and two tokens. The offline shell fixture gained 32 entries in
this pass. The printing refresh added 44 reprint rows and 57 booster rows
from the pinned Default Cards export. All five Academy fixtures replayed
their recorded Commands with the same offer labels.

The first CPython 3.13 run panicked while packing the previous-turn cast
count. The count was declared as an integer and written as a float.
`41ce3f4d0` uses an integer in the packed row. The regression checks both
packed seat rows and a real turn transition through policy input,
LLM text, and Academy. With the corrected extension, the pinned pilot
replayed and matched the original probabilities. Its weights and recording
stay at their original revision.

`17977fde7` records the `cr-effects` evidence at match-state hash version
37. The semantic kernel recorded 14 cases and 3,161 Commands with the
same counts and outcomes as the prior receipts. Academy parity checked
174 Commands, 175 checkpoints, and 1,050 viewer projections across live,
headless, and replay execution. The selected offers, presentation digests,
and stale-object and stale-revision checks matched the previous proof.
Earlier receipts retain their original bytes.

Sixteen focused Rust tests passed, covering the ledger, registered
Scryfall shells, printings, policy rows, learning tokens, card examples,
and the receipt inventory and seeded replay. The Python catalog naming
file, archive, focused text and wire tests, checked demos and navigation,
authored parity, and public API check passed. The changed Rust files
passed rustfmt. The workspace format check flagged existing lines in
eleven other files. Full Rust and Python suites and workspace Clippy
remain for CI and review.

## Pass 5 crew, copy order, and archives

CR 208.3a now exercises both Motorist branches. Finish after one tap for
a 6/6 Caravan, or tap both for a 7/7. Both lines preserve the tapped
creatures in the crew receipt and resolve the bonuses before the Vehicle
becomes a creature. The shared payment tests cover saddle and signed power,
including a negative-power creature whose inclusion makes the cost
unpayable. The finish offer reuses the native pay action and completes
automatically once no further legal tap remains.

Mirrorwing Dragon lets the caster choose which copy resolves first.
Both orders preserve the original spell while the choice is pending.
The two copies and targeting events publish when the order completes.
The witnesses reject early finish, duplicate copy recipients, and
stale Commands, and replay the committed choices on restored forks.

The archive fixture reconstructs and pins the full packed schema from
stacked base `f0096d010`. The reader restores absent fields as zeros,
validates the older fact kinds, and gathers restored rows with live
rows. Unknown layouts and truncated archives still fail admission.

The first Rust run passed 304 of 306 cases. The two crew fixtures assumed
identical untapped creatures had distinct offers. Selecting the actual
published Motorist and using two distinct positive-power creatures
corrected the fixtures. Both retries passed. The first Python run exposed
a nonzero cast count in the archive source and used a printed crew label
to find the priority offer. The tests now compare against zero-filled
columns and select the published activation. Both retries passed.

The rebuilt CPython 3.13 extension passed 20 focused archive, text, and
pinned-pilot tests, plus the public API check. Ten Academy fixture,
navigation, and authored parity tests passed. All four demos reached their
pinned decisions. Regenerating the 14 semantic-kernel cases and 3,161
Commands produced a byte-identical v37 receipt. Full suites remain for CI.

## Pass 6 revealed hands and pending choices

The stacked sync brought in MTG-588 `143d6edb6` at `e2ef0b233`. Pass 6
addresses all three findings from the concept review at `b1aaa0596`.
The ledger still covers all 278 examples. The 144 MTG-589 rows contain
92 tested and 52 needs.

Telepathy's controller now sees the same opponent hand in the native rows,
capture v7 and Academy. The native witness follows seven exposed cards
through another draw, a deck hypothesis, and exact-world materialization.
The sampler previously pinned an exposed hand only during a suspended
decision. It now preserves the exact cards in hand order at ordinary priority
too. Disenchant hides that hand again while the closed-deck minima survive
live play and snapshot replay. Before the reveal and from the other seat,
the hidden hand remains concealed.

Crew and saddle reserve their selected creatures and use their power before
any of them taps. The two orders of an untapped lord and the creature it
pumps can each pay crew 3 after a snapshot restore. Neither can finish
early. The Motorist, signed-power and saddle witnesses passed.

Mirrorwing's committed copy recipients use the same object references as the
offers. Reversing a prefix of two Gray Ogres produces distinct text aliases
and Academy references with the same stack and remaining offer. The prefix
survives restore and stays private to the acting viewer.

The first native Telepathy fixture omitted its own copy of the enchantment.
Adding that card let the test reach the sampling failure above. The Python
fixture also had to select Disenchant by its captured card alias. Both
retries passed.

The rebuilt CPython 3.13 extension passed the 11 focused text tests and
four controlled-search cases. The pinned pilot and public API check passed.
Academy's 12 navigation and demo tests and 30 protocol tests passed. The
frontend passed 306 board tests, five protocol tests, and Svelte diagnostics
with zero errors and warnings. The experience, replay, Study and advice
schemas were regenerated. The ledger guard and the frozen
`ur-vs-gw-5eed` semantic receipt also passed. Full debug suites remain for
CI.

## Pass 7 pending targets and exact decision evidence

MTG-588 `dffe296b8` entered at `666aa489b`. Gravebane Zombie's combined
shuffle fixture restores between casting Black Sun's Zenith and choosing X.
The revealed library appearance survives restore, then goes stale at the
shuffle while the placed Zombie stays on top. The native and Python
Telepathy cases cover the same sync through exposed-hand capture and replay.

Fork and the triggering-object copy path keep their targets in the suspended
resolution. The Fork witness preserves the original spell and resolving Fork
while the copy is pending. It restores after the first target choice, rejects
a stale revision and a stale object reference, and keeps an illegal inherited
target. The copy appears once with the full assignment. Redirect still swaps
two coupled targets on a live spell. Initial checks caught an unregistered
continuation field, and the fixture's first stack assertion omitted the
resolving Fork. The final focused run passed 12 Rust checks.

Arena's scalar frame version is recorded in evaluator context. Two restored
Mirrorwing branches with the same remaining offer and opposite committed
prefixes now produce different current frame hashes. The original projection
still reproduces the same hash for both branches. The current projection
contains the committed object references for the acting viewer.

Crew's two Hill Giants differ by a +1/+1 counter so both are separate
legal offers. Selecting either leaves it untapped through restore. The
summary gives its board number, and the Academy rail uses that same id for
inspection. The frontend passed the 118 prompt and rail tests and Svelte
reported zero errors and warnings.

The version-38 semantic corpus retained 14 cases, 3,161 Commands, and
15 Phase rows. Regenerating from the final engine produced identical bytes.
The ledger guard passed with 138 tested, 84 needs, and 56 out of scope.

The rebuilt CPython 3.13 extension passed 19 focused checks across the
pinned pilot, text and visibility, scalar and vector replay, Academy
navigation and checked demos, and authored parity. The vector test
passed with the locked DuckDB dependency supplied through uv. The public
API still matches its snapshot. The authored-match and parity receipts
kept the same 174 Commands, with 175 checkpoints and 1,050 viewer
projections. The stale-object and stale-revision proofs passed. The
version-37 receipts remain available for their recorded runtime. Full
suites and workspace Clippy remain for CI.

## Pass 8 restored target assignments

MTG-588 `5cbf69c3c` entered at `1741d0ee8`. The combined Gravebane Zombie /
Black Sun's Zenith witness passed after the sync, including revealed-library
identity through restore and the old appearance expiring at the shuffle.

The native continuation now projects the chosen target slots in order and
the current Keep target when that offer exists. The Fork / Arc Trail witness
includes a Keep offer with an expired inherited target and verifies that the
other viewer receives no assignment. Redirect / Arc Trail restores the first
choice, confirms Arc Trail still has its original targets, then completes the
swap. The first run of that test read the resolving Redirect from the top of
the stack. The corrected assertion identifies Arc Trail by its stack target.
All three focused Rust checks passed.

Six protocol schemas were regenerated. The 14 Python protocol tests and 13
TypeScript protocol tests passed. Svelte found zero errors and warnings.

The CPython 3.13 dev wheel passed the five focused text and decision checks.
Teach by Example and Biogenic Upgrade restore opposite Wind Drake orders
through text and Academy reconnect. Arena records distinct v2 frame hashes
while its v1 reader reproduces the frozen hash for both branches. The other
viewer sees neither assignment. Keep publishes `[373, 374, 372]` and
`[374, 373, 372]` on the two branches.

The scalar replay and both Arena log exports passed with the locked DuckDB
and python-dateutil dependencies supplied through uv. The first run reached
successful replay before the isolated log parser failed to import dateutil.
The public API matches its snapshot. The ledger contains 138 tested, 84 needs,
and 56 out-of-scope examples. Full suites remain for CI.

## Pass 9 retarget subjects and stack identity

`d1cb8d6d2` adds the viewer-scoped subject of a pending target change. The
Redirect restore identifies Arc Trail and completes the swap. Teach by
Example retains Biogenic Upgrade's subject and ordered targets. On the two
Counterspell branches, Academy reconnect and Arena name opposite Lightning
Bolts in the Keep offers. Each submitted offer counters the named Bolt.
Counterspell can remove the original Bolt before Teach's trigger resolves.
The restored choice still names the copy from its captured face and publishes
one copy at Wind Drake. The v1 Arena reader reproduces the frozen hash.

Both focused Rust card tests passed. The first package-wide test build hit an
undefined-symbol linker error in the unrelated observability binary. The
focused binaries built with incremental compilation disabled. The CPython
3.13 development extension passed three retarget tests, both scalar
replay and Arena export witnesses, and the checked Academy authored-match
parity receipt. The public API matches its snapshot.

All six protocol schemas were regenerated. The 14 Python protocol tests and
124 TypeScript protocol and prompt tests passed. Svelte reported zero errors
and warnings. The ledger has 138 tested, 84 needs, and 56 out-of-scope
examples. Full suites remain for CI.

## Pass 10 exact target identity

In `e8313808c`, Bolt Bend offers name Weaponize the Monsters abilities 214
and 213 individually in Academy and Arena. Restored branches join opposite
stack rows in v11 while both ability frames still link to permanent 202.
Academy rejects stale revisions and unknown offers without moving the game.
The accepted Command changes only the named ability's target.

Teach by Example offers Keep for the original Bolt's Wind Drake at 205 or
206. Each Keep offer carries the inherited appearance, and its execution
reference joins that permanent's row. The restored Fork witness still
offers Keep for an expired target without a live subject. The two Biogenic
Upgrade branches publish one copy each and resolve the original counter
shares on the selected creatures in the retained assignment.

The frozen Arena v1 hash reproduced. `origin/main` at `4433cd324` has no
Arena v2 writer or evidence. The v2 projection now records exact subjects
for stack targeting and Keep. The experience and capture schema shapes
remain valid, and the pinned pilot and historical capture reader passed.

Five retarget checks passed on the CPython 3.13 development extension, as
did scalar replay and both Arena log exports, the public API check, and the
Rust Fork witness. The checked authored-match parity receipt, 14 Python
protocol checks, 430 TypeScript board and protocol checks, and Svelte
diagnostics passed. The Rust files changed here pass rustfmt. The workspace
check reports formatting in other files already present in the base checkout.
Full suites remain for CI.

The first Bolt Bend recovery test needed a game record and passive opponent
to submit Commands through the server. The first counter-share assertion
read the damage-division column. The final witness resolves the copy and
checks the counters on the actual targets.

## Compression checks

The copy-target witness expected one stack entry while drafting, but its
fixture had already stacked Lightning Bolt and Gray Ogre before the trigger.
It now compares the whole stack before publication and checks that the final
choice appends one copy with the swapped targets.

The 15 focused Rust checks passed across the initial run and the four-test
engine retry. They cover the ledger guard, five layer examples, Fork,
Mirrorwing Dragon, Frontline Heroism and target legality. Seven Python checks
passed against the existing CPython 3.13 extension, including the frozen Arena
v1 frame hash. Four Academy board checks passed for hand visibility and
offer placement.

## Publication verification

The ledger classifies all 278 examples. Of the 144 MTG-588 left open,
92 have executable witnesses and 52 name missing mechanics. Three inherited
witnesses remain ignored under MTG-611 and MTG-612.

Rules, Scryfall shell conformance, and semantic conformance passed 312 tests.
The card suite passed all 1,708 selected tests. Disabling incremental
compilation resolved a macOS linker error and exposed the Motorist witness's
old assumption that a reserved creature taps immediately.
The witness now checks that both Motorists stay untapped during selection and
that the chosen contributors tap when crew commits.

The CPython 3.13 release extension rebuilt successfully. Across 202 Python
checks, 200 passed on the first run, including the pinned pilot, saved
observation archives, Academy demos and both authored-match receipts. The two
LLM text inventory checks were missing entries for double-faced orientation
and previous-turn cast counts, which the text already renders. All 14 selected
inventory and turn checks passed after the entries were added. The public API
snapshot matched. All 585 Academy board and protocol tests passed, and Svelte
reported zero errors and warnings.

The changed test passes rustfmt. The workspace format check identifies
inherited lines, and strict Clippy reports four diagnostics on declarations
already present in the base.

## Pass 11 Werewolf convergence

The sync at `0178bbaac` combined both token naming changes and their v38
receipts. Semantic Kernel Conformance passed at that revision. The earlier
Rust token guard reported Werewolf Ransacker as a text token. The Python
guard reported `286565959`, the text token for Huntmaster of the Fells.
Transform conditions now use `CardPredicate` against the resulting
permanent, so those printed names resolve to definition references in the
catalog. One trigger still handles Huntmaster's entry and transform events.

Both upkeep wordings now read `TurnHistory` through `TurnCasts`. The
Huntmaster witness covers zero spells, two spells divided between the seats,
and two spells cast by one seat. The packed observation still reads the
same prior-turn records by seat.

Five focused debug checks passed from `3c5b4c8ea`: Huntmaster, Afflicted
Deserter, the enabled CR 111.4 Dwarven Reinforcements case, and the effect
and trigger vocabulary witnesses. The nextest build took 13m 20s and its
four tests took 0.51s. The already-built trigger witness took 0.27s. The
native and Python catalog-wide name guards, full Rust suite and Academy
verification remain for the final Pass 11 validation.

## Pass 11 copy convergence

The 'Dane keeps the ability as written under CR 707.9b. Announcement
captures its unpriced definition before a choice or payment changes the
board. The finalized ability still supplies the costs and effects for
that activation. The regression pays zero with an injected power-based
reduction, sacrifices Aegis Turtle, and reads the acquired ability's
written `{1}` cost on the resulting zero-power Turtle.

`BecomeCopy` now selects which permanents copy a captured model. Clone and
Essence of the Wild share the entry copy replacement and its prospective
counter handling. Frontline Heroism and Gnarlback Rhino use one cast
target filter for the two wordings. The filter also accepts a player
subject for the two Danitha cards on MTG-542. The timed layer-1 copy
record and its duration stay together on MTG-543.

All 15 focused debug nextest checks passed across five card test roots
(`fe7d46d5-f692-4c4c-b7aa-57847bae2ad9`). The checks included the new 'Dane
regression, both entry copy orders, Altered Ego's superseded counters,
Frontline Heroism's choice, Gnarlback Rhino with a multi-target spell,
Unstable Shapeshifter and three learning-token witnesses. The build took
10m 09s and test execution took 3.4s. The previous active seat, refreshed
semantic receipts, catalog-wide guards, full Rust suite, and Python and
Academy checks remain for Pass 11.

## Pass 11 preceding active seat

The cast history now carries the preceding active player, including a
turn with zero casts and an extra turn taken by the same player. The
public ID reaches JSON, Academy and LLM text. Policy v11 appends a
viewer-relative flag, and the archive reader restores both prior v11
layouts with the flag clear. The match-state hash contract is v39.

The first full debug build caught two synthetic mana-payment activations
that predated the copy capture field. Both now use the shared activation
constructor. The same repair commit scopes the browser's tapped-card
check to battlefield cards and replaces the growing-catalog cutoff
fixture with a land offer after two legal casts. The cutoff and pool
identity checks passed on the existing extension. The Python protocol
models matched the updated schema.

The next build found that the exhaustive turn-state census still expected
36 fields. Its 37th row maps the stored seat to the observation flag.
The preceding-seat test, layout width, catalog name token guard and
nested payment test passed in the debug engine binary.

The v39 semantic ledger records 14 replay cases, 3,161 Commands and 15
phase-overlap rows. The replay identities and content digest moved.
The case inventory, command counts, outcomes and coverage fields equal
the v38 receipt. Bounded fuzzing passed all 32 cases and 7,285 Commands.

The rebuilt CPython 3.13 extension reports the same catalog digest as
the native v39 receipt. The public API snapshot check passed. Replaying
the Academy fixtures reached all four demo decisions and all five
choice-navigation prompts with the recorded offers. The new authored
authority receipt preserves all 174 selected offers and Commands, the
summary counts, and the winner.

Live, headless and replay execution agreed at all 175 authored
checkpoints, including 1,050 viewer projection checks and both stale
reference rejection witnesses. All 410 Python checks passed across
the model, archive, catalog, text, policy cutoff, runtime admission and
Academy suites. This included the pinned pilot. Release Playwright
passed both Precision demos and both mana-payment viewport tests.
Formatting and lint checks passed on the changed Rust and Python files.

The full debug Rust run passed 2,819 tests across 61 binaries with five
skips (nextest run `76012291-9456-4fa8-9a15-189f4d334978`). It includes
the ledger, Scryfall shell and printing checks, the catalog observability
guards and the frozen v39 replays. GitHub CI for the new commits runs
during delivery. The inherited workspace-wide formatting and strict
Clippy diagnostics remain documented above.

## Pass 12 shared cast counts and archive compatibility

Volcanic Torrent now reads the controller's current-turn casts through
`TurnHistory`. The old scalar reading is retired with a token rename. The
default `ThisTurn` and `Sum` fields are omitted on write and restored on read.
The token witness compares the compact program against the two-field format
used by MTG-542. Werewolf upkeep still reads the preceding turn through the
same count. The archive reader upcasts the v11 layout from before the rules
example fields. The intermediate branch layout had no retained ObservationBatch
archive.

The first compile of the token witness needed the qualified `serde::Serialize`
derive. After that fix, 101 focused Rust tests passed, covering the new token
witness, the historical rename guard, Volcanic Torrent, Huntmaster, and the
observability guard (nextest run `023b75b4-c9d8-486f-906a-ea6a975ce24f`).

The `cr-effects-cast-counts` semantic receipt keeps the 14 cases, 3,161
Commands, outcomes and 15 Phase rows of the preceding v39 receipt. The
serialized card definitions change the content digest and replay identities.

The CPython 3.13 extension matches the native content digest. The pinned pilot
and archive suites passed 17 tests, and `scripts/public_api.py check` matched
the snapshot. The checked Academy demos and navigation passed 11 tests.
The new authority receipt preserves all 174 selected offers and Commands,
the summary, and the winner. Live, headless and replay parity agreed at 175
checkpoints with 1,050 viewer checks. The two stale reference rejections and
presentation hashes matched the preceding receipt. The active receipts have
new paths, and the earlier v39 receipts retain their original bytes.

## Remaining mechanics

The 84 `needs` rows reference 70 mechanics. The 52 MTG-589 rows reference
47 of those mechanics. Each row becomes testable when every mechanic it
names is available. The table lists all references, including shared
dependencies from MTG-588.

| Mechanic | Ledger examples |
| --- | --- |
| `additional-upkeep-steps` | 500.10 #1 |
| `any-player-may-pay` | 101.2 #1, 608.3e #1 |
| `arbitrary-count-targeting` | 608.2f #2 |
| `as-enters-graveyard-exile` | 614.13a #1 |
| `aura-swap` | 702.65b #1, 702.65b #2 |
| `banding` | 702.22h #1 |
| `battles` | 701.27j #1 |
| `become-copy-effects` | 607.5a #1, 607.5a #2 |
| `bestow` | 601.3b #1, 702.103d #1, 702.103d #2 |
| `color-retaining-copy-exception` | 707.3 #1 |
| `companion` | 709.4b #2 |
| `conditional-copy-exceptions` | 707.9f #1 |
| `counter-replacement` | 701.24c #1 |
| `coupled-attack-restrictions` | 508.1c #1, 508.1d #1 |
| `creator-linked-token-cda` | 201.5a #1 |
| `damage-prevention-shields` | 120.4d #1, 120.4d #2, 611.2c #2, 615.4 #1, 615.11 #1 |
| `daybound-nightbound` | 701.27j #1 |
| `devotion` | 700.5a #1 |
| `draw-replacement` | 118.11 #1, 616.2 #1 |
| `dynamic-mana-abilities` | 106.5 #1, 106.6 #1, 106.7 #1 |
| `echo` | 702.1b #1 |
| `embalm` | 603.12 #1 |
| `enchant-player` | 713.8d #1 |
| `exchange-control` | 701.12a #1 |
| `fading` | 707.5 #1 |
| `fear` | 702.1c #1 |
| `first-draw-reveal` | 603.11 #1 |
| `flip-cards` | 110.5c #1, 707.3 #2, 710.2 #1 |
| `game-loss-replacement` | 400.6 #1, 704.7 #1 |
| `graveyard-continuous-effects` | 614.12 #2 |
| `haunt` | 113.6k #1 |
| `imprint-characteristic-cda` | 713.8b #1 |
| `infect` | 201.5b #1 |
| `keyword-sharing-upkeep` | 702.1c #1 |
| `kicked-mode-selection` | 601.4 #1 |
| `land-prohibitions` | 101.2 #1, 608.3e #1 |
| `landwalk` | 702.1c #1, 702.14d #1, 702.22h #1 |
| `life-floor-replacement` | 120.4d #2 |
| `life-gain-replacement` | 616.2 #1 |
| `life-payment-replacement` | 614.13b #1 |
| `linked-entry-choices` | 607.5a #1, 607.5a #2 |
| `linked-exile-pools` | 607.5 #1 |
| `modular` | 702.44c #1 |
| `monocolored-hybrid-mana` | 202.3f #2 |
| `morph` | 118.12 #2, 601.3e #1, 707.2 #2, 707.3 #3, 707.3 #4 |
| `multi-blocking` | 702.19b #1 |
| `multi-kicker` | 607.2i #1 |
| `non-mana-cumulative-upkeep` | 118.11 #1, 702.24a #2, 702.24b #1 |
| `opponent-graveyard-as-own` | 609.4a #1 |
| `outside-game-wish` | 728.2 #1 |
| `phyrexian-mana` | 107.4f #1, 202.3g #1 |
| `regeneration` | 201.5b #1, 607.2i #1, 608.2b #2, 614.4 #1, 702.1a #1 |
| `resolution-target-ordering` | 608.2f #2 |
| `restart-game` | 728.2 #1 |
| `retrace` | 111.4 #3 |
| `scavenge` | 702.1a #1 |
| `search-replacement` | 701.23f #1 |
| `shadow` | 509.1b #1 |
| `snow` | 702.14d #1, 707.9f #1 |
| `spell-cost-increases` | 609.2 #1 |
| `splice` | 201.5b #2, 702.47a #1, 702.47c #1 |
| `split-cards` | 702.1b #2, 709.4b #1, 709.4b #2 |
| `stack-continuous-effects` | 112.4 #1 |
| `sunburst` | 702.44c #1 |
| `temporary-ability-copying` | 607.5 #1 |
| `temporary-copy-effects` | 701.27d #2 |
| `toxic` | 702.164b #1 |
| `trample-over-planeswalkers` | 702.19c #1 |
| `undying` | 704.8 #1 |
| `wither` | 120.4d #1 |

### Proposed follow-on Tasks

These 15 proposals cover the 47 mechanics referenced by MTG-589.
The table above also covers the inherited MTG-588 proposals.

- **Casting costs and mana symbols** (`spell-cost-increases`, `monocolored-hybrid-mana`, `phyrexian-mana`).
- **Casting from alternate card text** (`split-cards`, `companion`, `splice`).
- **Alternate faces and face-down casting** (`battles`, `daybound-nightbound`, `flip-cards`, `morph`).
- **Copy duration and exceptions** (`color-retaining-copy-exception`, `conditional-copy-exceptions`, `temporary-copy-effects`).
- **Graveyard access and effects** (`as-enters-graveyard-exile`, `graveyard-continuous-effects`, `opponent-graveyard-as-own`, `scavenge`).
- **Characteristic calculations** (`creator-linked-token-cda`, `imprint-characteristic-cda`, `devotion`).
- **Prevention, destruction, and poison** (`damage-prevention-shields`, `regeneration`, `infect`, `toxic`).
- **Draw and life replacements** (`draw-replacement`, `life-gain-replacement`, `life-payment-replacement`).
- **Library, stack, and control events** (`search-replacement`, `counter-replacement`, `exchange-control`).
- **Combat assignment** (`banding`, `multi-blocking`, `trample-over-planeswalkers`).
- **Evasion and keyword grants** (`fear`, `landwalk`, `keyword-sharing-upkeep`).
- **Upkeep costs and fading** (`echo`, `fading`, `non-mana-cumulative-upkeep`).
- **Mana and artifact counters** (`snow`, `modular`, `sunburst`).
- **Aura attachment and exchange** (`aura-swap`, `bestow`, `enchant-player`).
- **Restart and outside-game cards** (`restart-game`, `outside-game-wish`).

### Compression checks

At `cf016fe95`, five copy tests passed for the 'Dane, Fork, Rhys and
Unstable Shapeshifter. Huntmaster and Village Ironsmith passed with the
paired upkeep triggers. The rebuilt CPython 3.13 debug extension matched
the active v39 content digest, and all 16 archive tests passed, including
the retained v11 fingerprint, the current round trip and corrupt inputs.

## Publication sync with FRA

Main advanced to `b47534d91` before publication. The merge uses the same
`TurnHistory` query for Werewolf and FRA counts, the same spell-target
filter for both Danithas, and one completed-turn record for the preceding
active seat, casts and player histories. The merged v11 layout keeps
main's columns as a prefix. The archive checks pin both earlier layouts.

The combined v40 native receipt retains main's 14 replay scenarios,
2,916 Commands, outcomes and 15 Phase rows. The catalog digest and the
replay and state hashes reflect the combined rules. Three seeded traces
were already different on main from the branch's v39 receipt. The Rust
protocol exporters reproduced the merged schemas byte for byte. Svelte
reported zero errors and warnings, and all 809 Academy frontend tests
passed.

The rebuilt CPython 3.13 extension and the native receipt report the same
catalog digest. The public API snapshot matched. Bounded fuzzing passed
all 32 cases and 7,257 Commands from seed 24301.

The refreshed Academy fixtures replay all four demo decisions and five
choice-navigation prompts with the recorded offers. The authored match
keeps all 174 Commands and the preceding receipt's summary. Live,
headless and replay execution agree at 175 checkpoints with 1,050
viewer projection checks. The stale object and stale revision witnesses
still reject. All 14 Python Experience protocol checks passed.

The focused Rust run passed 759 tests across nine binaries with four
skips. It includes the ledger, the FRA and Innistrad card tests, card
catalog and observability guards, state hashing, and semantic replays.

The broader Python run passed 189 of 190 checks, including the pinned
pilot and both retained v11 archive layouts. The remaining Arena v1
witness first failed because FRA opens new catalog slots and renumbers
the nine definitions in its fixture. Comparing the before- and
after-sync frames showed only those IDs had changed. The witness now
binds the prior catalog IDs by definition key. It passed on rerun with
the original digest, and the current projection still distinguishes
the two retarget assignments.

## Ship review after the FRA sync

The published run at `d99a1c7fd` reached the inherited Lost Days waterbend
witness before it had chosen Mirrorwing Dragon’s copy order. The engine
correctly held the four copies until the order was complete. Commit
`54df2a24a` selects the offered recipients before the existing receipt and
capacity assertions. The focused test passed with all five Lost Days frames
inside the 512-fact limit. The earlier kickstart KL assertion passed both
locally and in the published FRA run.

The review page records the shared turn-history and copy representations,
the Engine Budget measurements and the remaining QA findings. No follow-on
Tasks were filed. The existing delivery instruction is to remove
`scratch/` before landing PR #703.

The published Engine Budget compared `d99a1c7fd` with `5535060bb` on the
same runner. It recorded 38,575 to 38,321 steps/s, 54.928 to 55.206 s total
Search-64, and 1.371 to 1.397 s for the slowest reply. All headless and
search digests matched the FRA baseline. Per-seed counts and score digests
agreed, and the timing differences were within repeated-sample variation.

The published model check also failed at
`test_focus_object_incorporation`. The expanded catalog changes the seeded
initialization, and the test's action projection clipped both samples to zero.
The failure reproduced locally. Commit `4a2e5c407` gives the witness a
deterministic projection of the first focus slot and checks its exact value
and absent-focus behavior. The focused check passed with that repair.
