# MTG-725 open questions

- **`MEDIUM` cap sizing (reversible).** Taken: `44 h / $6.00 / 8` (exact 2× of
  `22 h / $3.00 / 4`). Alternative: `40 h / $5.50 / 6`.
- **Equal-updates endpoint against shorter frozen cohorts (reversible).** Taken:
  `equal_update_target` reads the highest shared update (`u400` / `u2000`).
  Alternative: mark equal-updates missing when the control ends early.
- **Keep `tla-v3` for the 4,000-step schedule (hard to undo once `tla-v3`
  control pins exist).** Taken: keep the version, dated ledger amendment.
  Alternative: bump to `tla-v4`. For `ship-review`. Note: MTG-655's 2,000-step
  TLA+FDN champion is also titled `tla-v3` but never used the standing `settings()`.
- **Equal-time endpoint release (changes a documented rule for future trials).**
  Taken: read once the candidate is past the control end. Alternative: wait for
  run end (~13 h later on L4). For `ship-review`.

- **`tla-v3` cohort owner (outward).** Recommended: steer MTG-662 to also pin
  the `tla-v3` `MEDIUM` cohort. Alternative: a separate Task. For `ship-review`.

- The evaluator uses Etude’s saved checkpoint order for the last save at each
  update, including saves on a continuation.
- Draft publication uses `gh pr create --draft` with the installed Loopflow
  version. Its `lf publish` command marks PRs ready.

# MTG-671 open questions

- **CR 601.2g/h payment order (needs a person).** The engine offers one interleaved
  payment decision and withholds a delve exile until a graveyard-reading mana ability
  is tapped. Following the rules' order (activate mana abilities, then pay) would remove
  delve-vs-mana coupling but changes the payment action space, replay digests and
  Academy's payment panel. Taken: leave as is (2a). Alternative: file a Task to study it.
- **One read set vs. direct/characteristic split (reversible).** Taken: one read set;
  Teval + Theorix runs a ≤ generic+1 state coupled search. Revisit if `bench_steps` shows it.

- The shared read slice uses a graveyard-and-exile revision so an exile-only
  zone move refreshes a layer that counts exiled cards.
- The catalog guard checks registered definitions and their inset spells.
  Catalog registration supplies the back faces, meld results, tokens and emblems.
- The ten-Forest regression treats 155 visited states as an upper bound so a
  cheaper search can pass. Its payable and unpayable controls cover legality.
- The classifier returns `None` for settled statics. A retained static may
  have an empty read set, so the catalog guard still checks it.

## MTG-685 sync

Main retains the shared scratch paths for MTG-671. The MTG-685 plan and tour
are archived in `.lf/scratch/mtg-685-review` alongside its earlier reviews.

## MTG-716 sync

Consign uses the composable target clause from main. Its ability branch adds
an optional kind restriction, so clauses that accept either ability kind keep
their existing serialized form.

## MTG-703 sync

The Academy fixtures use main's recorded commands, which match the Hobbit
branch's commands. The combined catalog gets new conformance receipts under
`hob-batch-1-target-clauses`. The main-side receipts remain as frozen evidence.

## MTG-716 and MTG-703 sync

Mind Twist selects X cards from the targeted hand and discards them as a
batch through the random selection path used by Curse-Marring Demon and
Getaway Barrel. The Academy openings retain main's Commands, which match
the FRA branch's Commands. The active receipts use the combined catalog.
The FRA review notes are archived in `.lf/scratch/mtg-716-review`.

## MTG-726 decisions after concept review 1 (reversible, taken headless)

- **Q1 → 1a:** `StaticAbility::Flashback` / `Disturb` stay as authored keywords
  expanding to a permission via `play_permission()`. Alternative: delete them
  and have authors write the permission (kickoff plan).
- **Q2 → 2b:** `CastWindow.free: bool` stays; fold to `cost: PlayCost` when a
  resolution-time cast first needs another cost.
- `play_route_code` fallbacks for new shapes: graveyard static → 7, exile
  static → 12, rather than appending codes 13+ (observed column).
- `MaxHandSize::Unlimited` absorbs both no-maximum variants.

## MTG-726 linked-exile query

- The shared query returns distinct `CardTypes` for the exact linked exile
  appearances. The predicate tests for a match and the discount counts the
  intersection. The linked-name predicate reads names through the same exile
  iterator.

## MTG-726 decisions after concept review 2 (reversible, taken headless)

- Combined offers: one offer per distinct resolved cast among unlimited/SelfCard
  routes, first admitting source named. Passed over: a fifth
  `PlayRoute::Unlimited(scope)` and splitting `PlayTerms` into admission/cast.
- Granted flashback = `LeaveStack::Exile` via `PlayTerms::flashback(cost)`.
  Passed over: `keyword` on `Effect::GrantPlay` (Option B).

## MTG-726 Pass 1 decisions

- Retain the priced obligations in the existing payment and carry stack
  departure and turn-limit use in the announced cast. Payment can remove the
  permission source without looking the terms up again.
- Compare timing, alternative-cost availability and waterbend along with the
  resolved cost, additional costs, spending and stack departure. This keeps
  routes that happen to have the same price but allow different casts.
- Forge's [MayPlay application](https://github.com/Card-Forge/forge/blob/master/forge-game/src/main/java/forge/game/staticability/StaticAbilityContinuous.java)
  passes the approving static to the card. XMage's [asThough query](https://github.com/magefree/mage/blob/master/Mage/src/main/java/mage/abilities/effects/ContinuousEffects.java)
  collects approving abilities. These paths preserve source identity and do
  not establish a precedent for merging equal offers.

## MTG-582 sync

The Academy openings use main's recorded Commands, which match the VOW branch's
Commands. The Hobbit and VOW receipts use the suffix `hob-batch-1-vow-commons`.
The branch keeps its VOW plan and tour in `scratch/`.

The MTG-582 compress pass keeps the existing JSON shapes for searches and
library looks. It uses the Serde attributes on each selection domain. The
VOW reading order and handoff record stay with its plan under `scratch/`.

The FRA sync uses the shared benchmark advance helper and keeps both catalog
fixtures' entries. The refreshed receipts use the suffix
`fra-special-guests-hob-batch-1-vow-commons`.

## MTG-726 sync

The active plan, concept review and tour stay with MTG-726. The MTG-725
versions are in their main commit. The VOW catalog and behavior tests keep
the incoming additions alongside the permission definitions and regression.

## MTG-726 Pass 2 decisions

- Hand-size adjustments add before clamping at zero. This preserves the
  previous result of `7 - 9 + 3 = 1` and the plan's net-adjustment rule.
- The v11 `no_maximum_hand_size` flag still requires a resolved unlimited
  effect and an unlimited effective maximum. Printed abilities remain in the
  card program, as the existing static hand-count witness expects.

## MTG-726 Pass 3 decisions

- Shared play scopes and linked-exile terms retire the old combined program
  tokens. Like-for-like duration and mana-value names carry their learned
  vectors forward. The numeric hand-size modifier supplies the vector for
  `MaxHandSize` in both the program and the effect-name table.
- Canonical match-state hash version 42 covers the new permission and
  announcement serialization. The new receipts use the `play-permissions`
  suffix.
- The pinned pilot replayed before recording. The declared vocabulary update
  changes only the recording's reason and revision.

## MTG-726 Pass 4 decisions

- The permission-heavy run uses 100 seeds and one basic land of each color
  after the opening decisions, so expensive permission sources enter play.
  All 12 route codes occurred in the resulting offers.
- Keep the exact label comparison to the original base. Use the synced
  base as a second control to attribute label changes from the VOW sync.

## MTG-726 decisions after concept review 3 (reversible, taken headless)

- **Q1 → 1a:** add `PlayCost::OwnManaCost` and `is_alternative()`; the four
  granted-flashback cards author it and legality stops reading `LeaveStack::Exile`
  for "is this an alternative cost". Passed over: keep the departure inference
  until jump-start lands. Adds one program token inside the declared pilot break.
- **Q2 → 2a:** resolve each route's permission once per offer in this Task
  (`Arc<StaticPlay>`, scope-only accessor). Passed over: only if CI's Engine
  Budget fails.
