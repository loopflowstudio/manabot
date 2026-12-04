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

## MTG-726 kickoff assumptions (reversible)

- **`StaticAbility::Foretell(ManaCost)` stays separate from `PlayPermission`.**
  Foretell from hand is a special action (`Action::Foretell`), and hidden-slot
  determinization (`possible_worlds.rs`, `selection_sampling.rs`,
  `known_decklist.rs`) queries `card.foretell()`. Once foretold, the exile cast
  permission is a unified `PlayPermission` with `PlayCost::Foretell` so swapped
  printings keep their own foretell cost.
- **`Effect::MayCast(CastWindow)` stays as the resolution-time cast verb**,
  sharing `LeaveStack` with `PlayPermission`.
- **`Effect::ExileLinked` keeps its exile-choice verb** (`Decision::ExileLinked`
  and `obligation::EXILE_LINKED`), replacing `LinkedGrant` with
  `Box<PlayPermission>`.
- **Iroh, Grand Lotus uses two `StaticAbility::PlayPermission`s** (Lesson `{1}`
  and non-Lesson normal cost), removing `GraveyardSpellsHaveFlashback` and
  `granted_flashback_cost` without a one-card conditional cost variant.
- **`NoMaximumHandSize` stays separate from `Modification::MaxHandSize(Set | Adjust)`**
  to keep `player::NO_MAXIMUM_HAND_SIZE` intact while unifying
  `StaticAbility::SetMaxHandSize` and `Modification::ModifyMaxHandSize`.
- **Wire / public API surfaces stay unchanged** (`CastPermissionData`,
  `protocol/*.schema.json`, `managym.CastPermission`, Academy UI,
  `actions.play_route` codes `1..12`), projected from the unified types.

