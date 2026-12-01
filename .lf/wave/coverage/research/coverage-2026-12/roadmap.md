# Card coverage roadmap — December 2026

Deliver Innistrad: Crimson Vow (VOW), then close tabletop Standard after the
January 2027 rotation and keep it current. Close Elemental, Crucible and
Gaelaria in that order, then finish with every paper card available in Arena.
The engine owns the same actions, observations and consequences for Academy,
bots, replay and search.

An identity is **admitted** when it maps to an eligible playable definition.
It is **verified** when it is admitted, has a directed test in
`managym/cards/tests/cards/<set>.rs`, and has no open linked defect. The
December snapshot counts admissions and gaps. Verified counts are unmeasured.

## Where coverage stands

Main at `bde0e6578` admits 1,137 deck-entry definitions. Of the 5,454 released
nonbasic paper Oracle identities currently Standard-legal, 983 are admitted.
The 2027 rotation removes about 1,642 of those identities after allowing for
reprints in surviving sets. The released survivor pool is 3,812 identities,
972 admitted and 2,840 missing. It excludes unreleased sets, including Nauctis.
Wizards schedules tabletop rotation for January 29, 2027, at the Nauctis
Prerelease. [Standard format][standard] · [Rotation list][rotation] · [Nauctis dates][nauctis]

| Surviving set | Admitted / Standard-legal nonbasic identities | Left |
| --- | ---: | ---: |
| FDN | 512 / 512 | 0 |
| TLA | 279 / 279 | 0 |
| FRA | 100 / 280 | 180 |
| HOB | 16 / 188 | 172 |
| MSH | 6 / 276 | 270 |
| SOS | 33 / 266 | 233 |
| TMT | 3 / 190 | 187 |
| ECL | 4 / 268 | 264 |
| TRK | 0 / 306 | 306 |
| SPM | 1 / 188 | 187 |
| EOE | 6 / 261 | 255 |
| FIN | 7 / 305 | 298 |
| TDM | 26 / 270 | 244 |
| DFT | 14 / 271 | 257 |

Set rows include released reprints and can overlap. The unique survivor
total counts each identity once. No currently Standard-legal identity depends
solely on a printing outside the premier-set list in this snapshot. Audit
adjacent products per release to catch an independently legal card, and keep
bonus-sheet and Commander membership distinct from Standard eligibility. All
512 FDN and 279 TLA Standard identities are admitted. TLA's TLE Play Booster
inclusions and FDN's ten Special Guests are separate Limited obligations
already indexed.
FRA's two open Tasks own the missing 180 and include the wider set ledger,
which counts 285 entries including basics. Their projected landing takes the
Standard survivor gap to 2,660. [November set ledgers](../standard-2026-11/README.md) · [MTG-542](loopflow://manabot/task/MTG-542) · [MTG-543](loopflow://manabot/task/MTG-543) · [MTG-544](loopflow://manabot/task/MTG-544)

A consistent source proxy rose from 338 to 480 to 1,097 UUID-literal card
definition rows in the November 5, November 22 and December 1 snapshots.
Over the same intervals, the shared state crate added 143 and then 258 named
enum variants, about 1.01 and then 0.42 per additional UUID-literal row.
This is a downward trend across those cohorts. A renamed or moved variant can
count as new, and large one-time refactors and different set mixes affect the
ratio. Use it to select a consolidation review, with the actual changed types
and cards in hand. [Counting method](inventory.md)

## Stage 1 — VOW, Standard, then release upkeep

Put VOW first in the target list order and carry it through its six existing
batches under MTG-576 while FRA finishes via its open Tasks. VOW falls outside
Standard. Its identities come out of the cube and Arena gaps by the same
first-list rule as Standard identities. Its work on day/night, transform,
disturb and linked faces gives later sets an exact-object fixture for
transforming permanents and cast-from-graveyard permissions. Reuse
transformation and identity in ECL, FIN and SPM where the
printed rules match. Day/night remains its own turn rule. [MTG-576](loopflow://manabot/task/MTG-576)

The proposed closure order groups sets that can share a prerequisite. A
shared engine change lands first with cards from both sets as witnesses.
Parallel card batches then own disjoint code and take at most two laptop
slots in total. The owner of a shared rules change gets one slot until the
interface settles.

| Order | Closures | Shared work to pull forward |
| --- | --- | --- |
| 1 | VOW | The existing batches exercise exact object identity through transform and disturb. FRA closure continues in parallel as slots allow. |
| 2 | HOB → MSH | HOB proves Adventure permissions, scoped choice results and viewer-safe piles. MSH reuses those results and extends contribution payments, exact activation counts and layered grants. |
| 3 | SOS → SPM | Close casting provenance, permission expiry and suspended choices in SOS. Reuse the casting context for SPM's alternate routes and independently castable faces. Coordinate SPM paper identity with its Arena printing. |
| 4 | TMT → ECL | TMT puts alternate and nonmana costs, exact cost witnesses and Classes through the shared transaction. ECL reuses that authority for colored reductions while closing characteristic queries, counter costs and transforms. |
| 5 | TRK | Audit the released list now and move its shared prerequisites into the first owning batch. Schedule its closure here with a small cross-set witness set before spawning card batches. |
| 6 | EOE → DFT | Both need exact contribution participants, activation history and effects that consult actual payment. Keep station and speed's individual timing inside those shared owners. |
| 7 | FIN → TDM | Reuse chapter scheduling, casting from other zones and scoped history. Test FIN's meld identity and TDM's related cast permissions with ordinary Adventure and transform examples. |

Finish MTG-597 before starting HOB so the remaining set closures can share
the same report. At each set, reconcile Oracle identities and faces, eligible
printings, reprints and exact catalog keys. Allocate missing cards by shared
mechanic and then by archetype, about 50 per PR. Use a mechanics-first PR where
a boundary changes, with a real card exercising the new path. Finish easy
composition in parallel where it touches disjoint code. Close with the
inventory and rules gates below. The November ledgers remain dated input and
should be reconciled against current main before assigning individual cards.
[November set ledgers](../standard-2026-11/README.md)

Start each upkeep audit when the released set's Scryfall data is complete,
including all faces and confirmed reprint/bonus-sheet membership. Use preview
lists to prepare shared mechanics and batches ahead of that trigger. Target
closure by release and record any late gap and its owner. Size the process for
roughly six releases and 1,600 new cards a year as a planning estimate. Slot
Nauctis and future releases into the queue as their inventories settle.
Rotating cards drop out of the Stage 1 queue and can return through a cube or
Arena. Full Standard deck coverage uses the legal list at the active date,
with ban and rotation updates. Track tournament match procedure alongside
that work. The existing Constructed API validates a supplied pool and limits.
[Managym format API](../../../../../managym/README.md)

## Stage 2 — Elemental, Crucible, Gaelaria

The December projections subtract Standard survivors and earlier cubes.
They predate the VOW subtraction.

| Cube | Copies | Unique Oracle identities | Missing on main | Standard closes | Added by this cube in Stage 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Elemental](cubes/elemental.md) | 542 | 401 | 210 | 46 | 164 |
| [Crucible](cubes/crucible.md) | 250 | 250 | 241 | 18 | 213 |
| [Gaelaria](cubes/gaelaria.md) | 545 | 511 | 470 | 78 | 326 |

The three lists contain 1,049 distinct cards. Of the 834 missing in December, 131
fall into the Standard survivor pool and 703 are net Stage 2 additions.
Elemental shares 13 identities with Crucible and 52 with Gaelaria. Crucible
shares 54 with Gaelaria. The last column also removes cards delivered by an
earlier cube.
The cube reviews link their per-identity ledgers and show proposed
mechanics-first PRs and cards the list owner can build or substitute. Each
ledger records its December delivery owner, including the Standard set or
earlier cube batch that accounts for a shared card.

Pull forward shared machinery proven by a Standard card and a cube witness,
particularly alternate costs, play from other zones, copy exceptions and
controller changes. Begin cube closure once the released Standard survivor
gap first reaches zero. From then on, Standard release upkeep keeps one of the
two card-Task slots and cubes take the other. Draft delivery and Limited
deck-building are dependencies owned by the Game product area.
`managym.format.Limited` can build against a supplied pool. The draft surface
needs pack collation, pick order, hidden information, replayable picks and a
handoff from each seat's pool into that API.

## Stage 3 — Arena paper cards

The snapshot contains 15,765 nonbasic Oracle identities with both a released
Arena printing and a released paper printing. That includes 10,311 beyond
current Standard and 11,953 beyond the released 2027 survivor pool. Main
already admits 1,123. The Standard survivor gap accounts for 2,840 and Stage 2
adds another 576 of the 703 net cube additions. That leaves 11,226 Stage 3
cards in the fixed snapshot, before subtracting VOW. [Arena set inventory](arena.tsv) · [Counting method](inventory.md)

Work newest first by the Scryfall release date of the first Arena-tagged set
bucket. Within each bucket, land reusable mechanic cohorts ahead of
definition-only batches. Plan around the full gap: Arena-first buckets include
sets such as Historic Horizons (313 remaining), Pioneer Masters (289),
Marvel Super Heroes Commander (283), Amonkhet Remastered (278) and Jumpstart
(276). Oracle identities represented by paper reprints remain in scope.
Rebalanced or digital originals with no paper Oracle identity stay outside
this stage. Size the queue using the measured authoring and verification
rates after Stages 1 and 2.
[Scryfall printing snapshot][default-cards]

## Infrastructure for scaling card work

| Sequence | Outcome |
| --- | --- |
| 1 | Finish the serial authoring-loop Tasks. MTG-585 separates an ordinary card edit from the engine rebuild, MTG-586 splits set builds and focused card tests, and MTG-587 improves fresh worktree setup and measures the build-machine tradeoff. |
| 2 | Build the repeatable release audit and ordered-target report in MTG-597 before HOB. Use the three records below to join Scryfall printing and Oracle membership to eligible catalog keys. [MTG-597](loopflow://manabot/task/MTG-597) |
| 3 | Reduce the parallel PR tax. Measure definition ID shifts, Academy fixture churn and merge conflicts in shared rules or guards. Preserve replay and checkpoint identities while changes are integrated. [MTG-598](loopflow://manabot/task/MTG-598) |
| 4 | Use MTG-230 to draft definitions from Oracle text against the existing type vocabulary. Author and review the effect, including choices and provenance, before its definition is admitted. |
| 5 | Measure costs that grow with catalog size at fixed gameplay. Include cold and incremental builds, model lookup storage, naming decision vocabulary and `Game` storage. Compare at the same deck, position and search workload. [MTG-599](loopflow://manabot/task/MTG-599) |
| Continuous | Consolidate duplicate operations where two mechanics demonstrate the same authority. MTG-492 is the worked example. Report variant additions and removals per newly defined card over a named cohort, then inspect the individual changes. |

[MTG-585](loopflow://manabot/task/MTG-585) · [MTG-586](loopflow://manabot/task/MTG-586) · [MTG-587](loopflow://manabot/task/MTG-587) · [MTG-230](loopflow://manabot/task/MTG-230) · [MTG-492](loopflow://manabot/task/MTG-492)

MTG-597 will use three records.

- `targets.tsv` orders the work with one row per list. VOW is first, ahead
  of the Standard sets, cubes and paper Arena lists.
- `targets/<list>.tsv` holds list membership with one row per Oracle ID,
  copies and name.
- `review.jsonl` holds card judgment by Oracle ID, with cohort, tier,
  dependencies and a directed obligation only where the card has one.

The report computes the first delivery owner from the ordered lists, along
with stage columns, per-cube additions and gap counts. The cohort stays in
the review record and the report derives the owner prefix for display. The
cube snapshot's `coverage_owner` and `standard-*` prefixes are computed
December values. Report new, reprinted, admitted and missing identities
separately for Standard and Limited, with verified counts beside admitted
counts once test and defect evidence is joined.

## Rules accuracy and verification

Begin with the existing CR example ledger and directed tests for core rules
(MTG-588), continuous effects, replacements and keywords (MTG-589), and
mechanic release-note sign-off (MTG-590). Bind the work to the wider CR index
(MTG-229). MTG-485 brings comparative engine research into card review.
MTG-591 uses XMage, Forge and Phase to find scenarios and derives expected
outcomes from Wizards' rules and rulings. MTG-592
checks whether Arena logs supply reconstructable scenarios and sufficient
visibility for the decisions under test.
[MTG-229](loopflow://manabot/task/MTG-229) · [MTG-485](loopflow://manabot/task/MTG-485) · [MTG-588](loopflow://manabot/task/MTG-588) · [MTG-589](loopflow://manabot/task/MTG-589) · [MTG-590](loopflow://manabot/task/MTG-590) · [MTG-591](loopflow://manabot/task/MTG-591) · [MTG-592](loopflow://manabot/task/MTG-592) · [Comprehensive Rules and release notes][rules]

Prioritize failure modes by what they catch per unit of work:

1. Assert exact target provenance and audit resolution fallbacks. MTG-486
   found that Raven Eagle's correct definition still applied an effect to its
   source after the player chose zero targets. Exercise legal decline (zero
   targets, no to a "may", X = 0), and separately exercise no legal choice with
   empty candidate zones. Assert only the effects still required by the
   printed instruction.
   [Decline and absent-choice witnesses, MTG-600](loopflow://manabot/task/MTG-600) · [Target-provenance audit, MTG-601](loopflow://manabot/task/MTG-601)
2. Cross-check structured printed fields against Scryfall with
   `check_scryfall.py`, then try rendering definitions back into comparable
   clauses. Keep manual review on clauses whose meaning the render loses.
   [Structured fields, MTG-603](loopflow://manabot/task/MTG-603) · [Oracle clause round trip, MTG-604](loopflow://manabot/task/MTG-604)
3. Exercise the same ability on a copied source, with a different controller,
   after its source leaves, with an illegal target and after being countered.
   Fuzz positions with coverage of which abilities resolve, recording seeds and
   cases the generator cannot reach. Add slow reference payment, targeting and
   combat damage calculations for focused differential tests where an
   independent implementation is tractable.
   [Lifecycle harness, MTG-602](loopflow://manabot/task/MTG-602) · [Ability coverage fuzzing, MTG-605](loopflow://manabot/task/MTG-605) · [Slow references, MTG-606](loopflow://manabot/task/MTG-606)
4. Use models reading viewer-safe game traces and 17Lands or trained-policy
   anomalies to choose cases to investigate. A usage or win-rate outlier is a
   prompt to inspect replay and verify a rule, with pool and policy differences
   accounted for.
   [Viewer-safe trace judge, MTG-607](loopflow://manabot/task/MTG-607) · [Card outliers, MTG-608](loopflow://manabot/task/MTG-608) · [17Lands data](https://www.17lands.com/public_datasets)

MTG-597 through MTG-608 are filed and unstarted. Use the code Graph
when scheduling the nine rules-verification Tasks in the coverage wave.

A mechanic closes when directed tests cover the applicable CR example and set
ruling, legal and declined decisions, relevant illegal or absent choices, and
the resolved consequence through the shared engine. Check equivalent Commands,
replay/fork identity and viewer privacy when the mechanic touches those
surfaces. Check real consumer budgets when it changes legal enumeration,
runtime or retained state.

A set closes when every in-scope Oracle identity maps to one eligible
definition, reprints and faces join correctly, each card has a directed
positive witness and applicable optional/empty-choice coverage, and its
mechanic findings are recorded. Cards with open linked defects can still
count as admitted. Exclude them from verified totals.
Tie the test evidence to a revision and scope so a later defect can be
mapped to the runs whose conclusions depend on it.

## Sequence and dependencies

| Now | Next | Waits on |
| --- | --- | --- |
| VOW first, with open FRA closure in parallel | Standard pairs starting with HOB → MSH, with upkeep starting at the next released inventory | MTG-597 before HOB, confirmed set lists and owning mechanics, at most two card Tasks at once |
| Build-loop Tasks (MTG-585–587), repeatable set audits (MTG-597) and core CR examples | Focused rules tests | Build chain in order, exact identities and source witnesses |
| Shared cube mechanics with Stage 1 witnesses | Elemental → Crucible → Gaelaria closure in one slot and Standard upkeep in the other | First zero released Standard survivor gap, and a playable draft-to-deck path to claim cube play |
| Arena inventory and log feasibility | Arena paper-card backfill, newest first | Measured authoring and verification workflow, with overlaps removed |

For rough planning, call the remaining Standard effort 1, the cubes about
0.3, and Arena about 2–3. Those relative effort estimates assume lower marginal
authoring effort as the shared mechanics and tooling mature. Re-estimate from
merged cohorts.

[standard]: https://magic.wizards.com/en/formats/standard
[rotation]: https://www.magic.wizards.com/en/news/announcements/banned-and-restricted-october-12-2026
[nauctis]: https://magic.wizards.com/en/news/feature/collecting-nauctis-the-sunken-realm
[default-cards]: https://api.scryfall.com/bulk-data/default-cards
[rules]: https://magic.wizards.com/en/rules
