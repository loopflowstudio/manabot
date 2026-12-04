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

## MTG-706 assumptions (reversible)

- The sync at `76532034d` keeps the HOB 2 plan in the shared scratch path. The MTG-725 plan is recorded in that main commit.
- **Recruit composed as a catalog helper (no dedicated `Effect::Recruit`).** Zero HOB cards trigger on or replace "recruit" as a keyword action, and `Decision::Discard` already populates `frame.this_way` through `discard_batch(EventBinding::ThisWay, ...)`. Taken: compose `recruit()` in `managym/cards/src/hob.rs`; promote to an engine variant only if a future card references recruit events.
- **Unifying `Effect::AttachSourceTo` -> `Effect::Attach` (M5).** Taken: unify into `Effect::Attach { attachment, what }` (defaulting `attachment` to `ObjectSelector::This` with `skip_serializing_if`) and map `Effect::AttachSourceTo` -> `Effect::Attach` in `managym/src/cards/token_renames.rs`. Reversible fallback: keep the variant name `AttachSourceTo` and add optional `attachment` if any frozen pilot asserts the literal name without `token_renames.rs` resolution.
- **`Dwarven Shortsword` + token doubling.** Taken: follow `CreateTokens("token.dwarf_2_2_r", 1)` with `SelectCards` from `CreatedThisWay` (`min: 1, max: 1`) -> `Attach(This, Selected)`, which skips trivially for 1 Dwarf under `skip_trivial` and offers a complete choice when Bard creates 2 Dwarves.
- **`token.bird_soldier_4_4_w_flying` color.** Scryfall's THOB token JSON (`9ed2d2f3-e1b0-41e0-a29d-31624e5e9004`) currently has `colors: []`, while `The Eagles Are Coming!` Oracle text explicitly specifies "4/4 white Bird Soldier creature token with flying". Taken: set `Colors::from_iter([Color::White])` per Oracle text.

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

## MTG-706 sync with VOW

The combined effect catalog has 104 variants. Bramble Armor uses the
shared attachment effect, and zone movement keeps both resumable draws
and library placement. The VOW receipts carry forward. The HOB 2 plan
refreshes combined-catalog evidence in Slice 6.

Tarmogoyf landed on main in `4433cd324`. MTG-706 covers the 41 HOB cards.

## MTG-706 slice 6 (reversible)

- Receipt suffix `hob-2-scoped-results` names the active combined catalog.
  The earlier suffixes kept growing (`fra-special-guests-hob-batch-1-vow-commons`).
- The local venv got the locked `dev` extra through
  `uv sync --extra dev --inexact --no-install-workspace`, so the editable
  engine and its installed release extension stayed in place.

## MTG-706 concept review (pass 7, reversible)

- **`equipped` representations.** Taken: cut the departed field, and the in-layer path too if the MTG-671 catalog guard would refuse an under-read static. Alternative: keep the in-layer path as an untested guard. For `ship-review`.
- **Spell division unification.** Taken: deferred as a Task to file. Alternative: wait for a second card that needs the spell-only shape.
