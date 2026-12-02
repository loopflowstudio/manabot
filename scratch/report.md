# MTG-589 Comprehensive Rules examples report

MTG-588's first runs, consumer checks, compression checks, publication checks
and follow-on grouping are recorded at `7873b46a9:scratch/report.md` (PR #684).
The publication checks cover the Linux `Game` size fix, Academy fixture
refresh, and paired Engine Budget timing result for MTG-588. Its QA run used
MTG-588's ledger statuses. [MTG-588 QA](qa.page.html)

The inherited `cr-examples` receipts record the MTG-588 catalog. Pass 4
refreshes them with MTG-589's catalog.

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

Pass 4 still needs the catalog and opening-fixture refresh, v37 semantic
receipts, rebuilt CPython extension, pinned-pilot and Python runtime checks,
and the follow-on grouping. The current crew payment closes as soon as the
required power is reached. The separate rules gap for additional voluntary
contributors is recorded in [questions](questions.md).
