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
