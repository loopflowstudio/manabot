# Open questions (MTG-622)

- **Value algebra ownership (settled).** MTG-543's plan at `450b455dd`
  records Pass 12a (`b853e9083`, in this branch) as the `LayerValue`/
  `LayerCount` deletion; nothing remains queued twice.
- **Sync choice.** Keep MTG-622's plan, questions and concept review at the
  shared scratch paths. The incoming MTG-543 plan and its fixture refresh
  notes are at `cefb1b29e:scratch/plan.md`. Keep the Bloom Tender checkpoint
  arm because this checkout omits the paired Kuruk benchmark recipes and
  helper.
- **Review Q1 (taken: a)** — conditions and cost reductions converted here,
  not in a follow-up. Alternative: costs here, conditions later (second round
  of token retirements).
- **Review Q3 (taken: `ObjectSelector::Affected`)** — layer-only selector for
  the affected object. Alternative: keep that read outside `EffectValue`.
- **Hand size.** Pass 1 chose `PlayerQuantity::CardsInHand` for the public
  per-player count. `You`, `EachOpponent`, and resolution targets use the same
  quantity without widening access to hidden card selectors.
- **Filtered moved counts.** Pass 1 chose `Matching` to filter the live
  successors. Pass 2 applies that choice throughout the catalog. Bare
  `Moved.count()` keeps its committed-move count.
- **Evaluation environments.** Resolution and static prices share
  `GameValueEnv` with an optional frame. Layers have a separate environment
  over the intermediate board.
- **White Lotus Tile.** Its live helper includes noncreature permanents with
  creature types. Preserve this behavior when replacing the helper with
  `Aggregate::MostCommon`.
- **Distinct names.** The surviving comparison is
  `ControlsDistinctNamesAtLeast`. Its old variant also encoded plain counts,
  so it has no single learning-token successor.
- **Affected printing.** Off-battlefield CDA queries use the same evaluator
  with the affected printing bound. In a layer pass the evaluator reads the
  actual affected object from the intermediate board.
- **Value witnesses.** Engine unit tests pair tokens with text through the
  private formatter. Card observability tests check the registered programs
  and the description exposed on Station's stack object.

## Sync onto MTG-543 at `4a40b83a8`

- Kept MTG-622's shared value evaluator and the parent's set-crate layout,
  source-relative predicates, `PaymentCost` activations and `MayCast` windows.
  Solstice Revelations uses a composed Mountain count for its cast bound.
  Search Party Captain reads declared attackers through `PlayerQuantity`.
- Kept the parent's retirement of historical layer tokens, including
  `LayerValue::Fixed`. Both the old layer spellings and the superseded
  intermediate `EffectValue` spellings have dispositions in the same table.
- The parent's current plan and fixture-refresh decisions are recorded at
  `4a40b83a8:scratch/plan.md` and `4a40b83a8:scratch/questions.md`.

## Sync onto MTG-543 at `7420322e6`

- Kept MTG-622's plan at the shared path. The incoming commits update only
  MTG-543's Pass 12 notes. Its cast-window verification and MTG-589 integration
  direction are at `7420322e6:scratch/plan.md`.

## Sync onto MTG-543 at `424cd5084`

- Kept MTG-622's arithmetic and player-quantity imports alongside the
  parent's distinct-name search and each-player choice changes. The parent's
  remaining fixture work is recorded at `424cd5084:scratch/plan.md` and
  `424cd5084:scratch/questions.md`.

## Pass 4 verification choice

- Used `CARGO_PROFILE_TEST_OPT_LEVEL=0` for the local debug suite after the
  optimized debug build made slow progress on the shared host. Nextest keeps
  the `ci` profile's test timeouts and Rust keeps debug assertions enabled.

## Concept review at `19559915c` (taken headless, for ship-review)

- **Q1 (taken: a)** keep Raid's `history.attacked` flag rather than comparing
  `CreaturesAttackedThisTurn` with 1 (the count is 0 off your own turn).
- **Q2 (taken: a)** findings 1–3 all in this Task (Pass 5), so retirements
  land in one round. Alternative: finding 1 as its own Task after.
- **Unavailable reads stay 0 in release**; the catalog test is the guard.
  Alternative: hard error, passed over to keep training runs alive.

## Pass 5 choices

- Both spell discounts bind the object that grants them. The catalog guard
  permits source reads in their conditions and amounts. `This` reads the live
  source's card properties during pricing. `ActiveIf` binds its source, as
  Alacrian Jaguar's saddled condition requires. A retained CDA reads its
  affected printing.
- `Moved` filtered counts and property reads use LKI once per departure or
  the surviving arrival for other moves. Zone-qualified counts keep checking
  current arrivals.
- Renamed the lower clamp to `floor_at`. The delayed counter test already
  used a dynamic lower bound.
- The pinned pilot exposed five missing dispositions from the distinct-name
  search migration. Retired the serialized `end` field and four execution
  labels. The graveyard-specific label had its own learned row, while the
  retained rename from `hand choices remaining` already binds the shared
  `revealed choices remaining` row.

## Sync onto MTG-543 at `450b455dd`

- Kept MTG-622's plan. MTG-543's Pass 12d payment and fixture changes are
  recorded at `450b455dd:scratch/plan.md`.
- FRA uses the incoming single-pick Behold cost alongside the composed player
  quantities. `revealed lands` retires independently because stored writers
  can already have distinct learned rows for `revealed lands` and `revealed cards`.

## Pass 6 fixture choice

- Keep the MTG-543 conformance receipt as recorded. The shared manifest and
  Phase matrix can generate a new receipt for the combined catalog. Refresh
  live Academy fixtures by replaying their recorded commands with the same
  setups and decision kinds.

## Concept review at `5035eb902` (taken headless, for ship-review)

- **Q1 (taken: a)** both findings (unclassified value slot, damage
  replacement bindings) in Pass 7. Alternative: deliver as built and file one
  small Task.
- **Q2 (taken: a)** MTG-622 owns the merge; MTG-543's plan already records it
  done in Pass 12a.

## Sync onto MTG-543 at `46994a5e3`

- Kept MTG-622's Pass 7 plan and its matching concept-review source and
  page. The incoming changes were scratch files only. MTG-543's Pass 13
  and FRA choice review remain at `46994a5e3:scratch/plan.md` and
  `46994a5e3:scratch/concept-review.page.html`.

## Publication sync onto MTG-543 at `d2af7dfac`

- Keep MTG-543's serialized `TurnHistory` for committed turn counts and its
  `StationAmount` receipt read for the power-or-toughness rule. Both use the
  shared evaluator. `PlayerQuantity` keeps life totals, hand size and the
  current turn's attacker count.
- Refresh Academy from MTG-543's opening Commands and re-record the composed
  values evidence with the combined catalog. Keep MTG-543's frozen receipts.

## MTG-622 ship-review, decision pass 1

- Iterate for the authored-match evidence. The publication pass reproduced
  semantic-kernel outcomes and the five Academy opening decision kinds.
  Academy contracts then exposed two other live consumers of frozen evidence.
  The terminal match still uses 174 commands and has the same winner.
  Keep the FRA receipts and add a composed-catalog pair.
- Keep the two target-share reads and the dedicated graveyard query. Revisit
  the first with an end-to-end division trace if requested and the second
  when another card needs a player aggregate.
- Keep the existing `ContextRead` traversal. A concrete retention gap would
  justify touching observation and trigger callers together.
- The Teval hang is tracked in MTG-671 with reproductions on both engines.
  Keep the pre-existing generic life-loss wording outside this refactor.
  No additional Task cleared the bar.
- The published head's Engine Budget passed against the recorded reference.
  Use its paired artifact for timing. The earlier Pass 4 sample remains
  historical evidence of matching trajectories.
- Leave the shared CI repairs with MTG-543. The exact parent has the same
  eight failing Rust cases and diagnostics, the protocol schema failure,
  three observation archive layout failures and three simulator failures.
  The extra CPU gradient tolerance failure can be retried in CI.

## Sync onto MTG-543 at `c9c30246c`

- Port the direct controlled-permanent count into the layer and retained-printing
  readers of the shared evaluator. The selector must have no exclusions, mana
  value limits, extra predicates or zone restriction. Keep the incoming Suki
  control-and-phasing regression.
- Keep MTG-622's plan and reading order. The parent's measurements and witness
  choice remain at `c9c30246c:scratch/plan.md` and
  `c9c30246c:scratch/questions.md`.

## Concept review at `a28d4cbb3` (taken headless, for ship-review)

- **Q1 (taken: a)** keep `Player` and `TurnHistory` as two variants; revisit
  when a card needs a player aggregate. Alternatives: fold here (token
  retirements now) or file the fold as its own Task.

## Compression after the publication sync

- Treated changes inherited from MTG-543 as the baseline. Kept the measured
  battlefield count paths and shared their selector check with condition
  thresholds. Player and turn-history reads share the selected seats while
  retaining their distinct program tokens.

## Publication sync onto MTG-543 at `2fcba4080`

- Moved the parent's direct graveyard count into the shared evaluator's
  retained-printing reader. The parent adds a Dragonfly Swarm witness in hand.
  Keep MTG-622's plan and tour. The parent's measurements remain in its commit.

## Publication sync onto MTG-543 at `40bfbbd0c`

- Keep the parent's mana classification change. Its 13 focused debug checks
  and matching step and search digests are recorded in its plan. Only the
  scratch files conflicted.
- Against this parent, the enum drops from 41 variants to 17 and card
  definitions change in 49 set files. MTG-543 already removed `LayerValue`
  and `LayerCount`. MTG-622 moves those layer expressions onto its shared
  evaluator and updates the stored token dispositions for composed values.

## MTG-622 ship-review, decision pass 2

- Advance to delivery. The prior pass requested two authored-match receipts.
  `8f97b882b` binds both consumers to the composed catalog. The 174 Commands,
  legal offers, presentation tracks and outcome match FRA, while the new
  parity receipt verifies 1,050 viewer projections. Academy contracts passed
  on the next completed CI run and the latest sync. QA restored possessive power and
  toughness wording in `f6a79493e`.
- Keep the settled player and turn-history split. Keep the two target reads
  and revisit stack-retention traversal only if a retention gap appears.
  These are headless choices. Teval already has MTG-671. No new Task cleared
  the bar.
- Engine Budget on `851b9795b` stayed within 10% with matching digests. The
  paired data show higher CPU time at the same simulation counts. This
  measurement includes the FRA stack. At `7685eb2d4`, the Rust, protocol and
  simulator failures match the exact FRA parent. Pending model and budget
  checks go to delivery alongside the inherited FRA failures.

## Main sync

Use main's entry projection and committed state-trigger timing with the shared
value evaluator. Odric uses the optional list on the keyword property with
`Aggregate::Distinct`. The new receipts are named
`vow-training-disturb-composed-values` for the catalog they bind.

## Sync onto Scene at `d33f5d548a`

Take the incoming Academy fixture commands, configurations and retained frame
keys as the replay seeds. Both sides agree on the commands and configurations.
Use `scene-vow-training-disturb-composed-values` for the combined receipts and
keep the incoming Scene receipts as frozen evidence.
