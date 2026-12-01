# MTG-589 Comprehensive Rules examples report

MTG-588's first runs, consumer checks and follow-on grouping are recorded in its
report at `905ba33f9:scratch/report.md` (PR #684).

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
