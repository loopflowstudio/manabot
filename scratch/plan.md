# MTG-676 Plan: Bargain Cost Permissions & Sacrifice Reservation

Task `MTG-676` fixes a pre-existing rules bug on `main` (`ac7e2ee22`), found as finding F4 during `MTG-577`'s review (`cfd9b8624`): `can_pay_cast_with_targets` (via `can_pay_priced_spell`) evaluates a proposed bargain sacrifice through `can_pay_mana_and_life` before computing `spell_help` permissions, so its legality answer can disagree with `cost_components` and `sacrifice_payment_choices` when casting follows.

## Scope Sort

- **New cards:** None (bug fix against existing catalog at `ac7e2ee22`; no set ledger edits).
- **Buildable now (Slice 1):**
  - Unify `Game::can_pay_priced_spell` (`managym/src/flow/play.rs`) so Bargain (`cast.kicked && card.bargain()`), printed additional sacrifices (`CostComponent::Sacrifice` in `extra`), and ordinary casts all share one payability authority (`Game::payable_with_help_life_and_sacrifice` in `managym/src/flow/mana/help.rs`) with `spell_help` permissions, `life`, and `SourceReservation::owed(permanent, false, true)`.
  - Add directed tests in `managym/cards/tests/cards/woe.rs` (`Archon's Glory`) and `managym/cards/tests/cards/afr.rs` (`Deadly Dispute`).
- **Out of scope / owned by other Tasks (no one-off shortcuts):**
  - **`Forage` + `Delve` graveyard-card reservation (`can_forage` / `forage_objects`):** Owned by sibling Task `MTG-675` (*Pay costs and choose entering faces in the Comprehensive Rules order*). Passing `spell_help` blindly into `can_forage`'s graveyard branch without reserving the 3 forage cards would double-count graveyard cards for forage and delve; leave `can_forage` on its current path until `MTG-675` lands unified graveyard reservations.
  - **`Howling Moon` (`vow.rs`):** Owned by parent Task `MTG-577` (PR #704, unmerged on `main` at `ac7e2ee22`). On `main`, the directed test substitutes `Elemental Bond` (`ori.rs`, an inert `{2}{G}` enchantment with identical card type and mana cost) plus opponent's `Thalia, the Survivor` (`fra.rs`, taxes noncreature spells by `{1}`) so `Archon's Glory` is priced to `{1}{W}` with registered cards and no fixture-cost override. See `scratch/questions.md`.

## Shared mechanisms

### Unified spell-cast payability with proposed sacrifice and `spell_help` permissions

- **Comprehensive Rules:** CR 601.2a (a spell cast from the graveyard is already moving to the stack and cannot pay its own delve cost), CR 601.2f–h (locking total cost with static grants/taxes, activating mana abilities, and paying non-random costs in any order), CR 702.166a (Bargain), CR 702.66a (Delve), CR 702.51a (Convoke), CR 702.126a (Improvise).
- **Single engine owner:** `Game::payable_with_help_life_and_sacrifice` in `managym/src/flow/mana/help.rs` (with `payable_with_help_and_life` delegating to it with `sacrifices: None`), called by `Game::can_pay_priced_spell` in `managym/src/flow/play.rs`. This mirrors `Game::sacrifice_payment_choices` (`managym/src/flow/mana.rs:4772–4798`), which already builds one `PaymentModel` with `payment.help()` and clones/reserves `SourceReservation::owed(permanent, false, true)` per candidate.
- **Wire and observation shapes:** Unchanged. No new `AdditionalCost`, `CostComponent`, `Action`, `Decision`, v11 column, learning token, or Experience/Protocol schema field.
- **Peer precedent:** [Phase](https://github.com/phase-rs/phase) `crates/engine/src/game/casting.rs` (`reserved_mana_payable` L14137–14146, `reserved_assignment_payable` L14151–14171, and `cast_mana_affordable` L14320–14332) routes every cast total carrying a `PaymentReservation` through the same mana/help payability authority (`can_pay_cost_after_auto_tap` / `can_feasibly_pay_mana_cost_with_options`) with `object_id`, so delve, convoke, improvise, and spell-origin exclusions never diverge when a sacrifice or life cost is proposed.
- **Adopt vs. diverge:** Adopt Phase's single-authority invariant so priority/announcement legality (`can_pay_cast_with_targets`) and payment-time sacrifice legality (`sacrifice_payment_choices`) evaluate identical `spell_help` permissions, `life`, and reservations. Diverge from Phase's `reserved_payment_state` scratch `GameState` clone: keep managym's inline `PaymentModel` + `SourceReservation::owed(permanent, false, true)` inside `PaymentScan`, constructing the base `PaymentModel` and `obligations` once outside the candidate loop and short-circuiting immediately on empty candidate slices or `help == Help::default() && permissions.waterbend == 0`. This avoids `Game` clones per candidate on crowded boards and preserves RL/self-play throughput and exact search forks.
- **Affected workload:** See [`## Stress shapes`](#stress-shapes) (`bargain-forage` and the Bargain + Delve/Improvise crowded-board check).
- **Directed Rust tests:**
  1. `woe::archons_glory_bargain_uses_delve_from_teval`: Control `Teval, Arbiter of Virtue` + `Elemental Bond` + one `Plains` + `Hill Giant` in graveyard, opponent controls `Thalia, the Survivor` (pricing `Archon's Glory` to `{1}{W}`). Assert across `ManaPayment::Manual` and `ManaPayment::Auto` that without `Hill Giant` the spell is uncastable; with `Hill Giant` it is castable, offers `PayCost` (Bargain) + `Decline`, sacrifices `Elemental Bond`, exiles `Hill Giant` via delve, pays `{W}` from `Plains`, records both `(How::Sacrificed, Toward::Bargain)` and `(How::Exiled, Toward::Delve)` on the receipt, and grants `+2/+2`, `Flying`, and `Lifelink`.
  2. `woe::archons_glory_bargain_reserves_sacrifice_against_treasure_mana`: Control `Teval, Arbiter of Virtue` + one `Treasure Token` (no `Plains`) + `Hill Giant` in graveyard, opponent controls `Thalia, the Survivor`. Assert `Archon's Glory` is castable unbargained (Treasure for `{W}`, `Hill Giant` for `{1}`) and Bargain is **not** offered because reserving the Treasure blocks sacrificing it for `{W}`.
  3. `woe::archons_glory_bargain_allows_improvise_tap_before_sacrifice`: Control tapped `Ironheart, Clever Champion` (grants Improvise to noncreature spells) + `Plains` + untapped `Treasure Token`, opponent controls `Thalia, the Survivor`. Assert Bargain **is** offered and completes by reserving `Treasure Token` for Bargain, tapping that same `Treasure Token` for Improvise (`{1}`) + `Plains` for `{W}`, and sacrificing it as payment finishes (CR 601.2h).
  4. `woe::archons_glory_flashback_bargain_delve_excludes_itself`: Control `Iroh, Grand Lotus` + `Teval, Arbiter of Virtue` + `Elemental Bond` + `Plains`, opponent controls `Thalia, the Survivor`, `Archon's Glory` in graveyard. Assert uncastable when no other graveyard card exists (CR 601.2a: `help.delve = Some(object)` excludes itself via `graveyard_payers`); with `Hill Giant` added, Bargain is offered and only `Hill Giant` is offered to delve.
  5. `afr::deadly_dispute_additional_sacrifice_uses_delve_from_teval`: Control `Teval, Arbiter of Virtue` + `Swamp` + `Gray Ogre` + `Hill Giant` in graveyard, `Deadly Dispute` (`{1}{B}` + sacrifice creature/artifact) in hand. Assert castable, sacrifices `Gray Ogre`, exiles `Hill Giant` via delve, pays `{B}` from `Swamp`, draws 2, and creates a Treasure token.

## Stress shapes

- `bargain-forage` (`managym/examples/bench_states.rs`): `Archon's Glory` + `Feed the Cycle` with `N` artifacts/tokens (cycling Food, Treasure, Prophetic Prism, Kyoshi Battle Fan, Ally token) and `N` graveyard cards at priority and `KickerChoice` / sacrifice selection; sacrifice candidates and graveyard cards grow with `N` (`4, 8, 16`).
- `bargain-delve-crowded` (check via `bargain-forage` or a compact follow-up recipe if needed in `card-perf`): `Archon's Glory` + `Teval, Arbiter of Virtue` + opponent `Thalia, the Survivor` + `Plains` + `N` artifacts/tokens (including `Treasure`) + `N` graveyard cards at priority `can_pay_cast` and `KickerChoice`; bargain candidate checks and delve graveyard scan grow with `N`.

**Cache ownership and scaling:** `PaymentScan` (`game.payment_sources`) caches `Arc<Vec<ManaSource>>` once per player per legal-action pass; `PaymentCache` (`game.payment_cache`) caches pure payment solver queries. Inside `payable_with_help_life_and_sacrifice`, building `PaymentModel` (including `CoupledPayment::new` and `mark_help_taps`) and `obligations` **once** before iterating over `sacrifices` keeps setup O(S) per castability query instead of O(N·S); per candidate, `model.clone()` is an `Arc::clone` and `reserve_source` detaches the `Vec` only if the candidate carries a `sacrifice_source` mana ability. Returning `false` before model construction when `candidates.is_empty()` avoids work when no sacrifice exists.

---

## Build Slices

### Slice 1 — done (`10aa64d72` engine + 3 tests; follow-up commit adds Improvise and flashback self-exclusion tests and reads delve receipts by the exiled appearance, `now(&s, giant)`)

- Built simpler than planned: no new `payable_with_help_life_and_sacrifice`; `payable_with_help_and_life` takes the optional sacrifice and `can_pay_priced_spell` routes Forage first, then printed sacrifice, Bargain and the plain cast through one `payable` closure.
- Checks passed (2026-12-03, uncommitted tree on `10aa64d72`): `cargo test -p managym-cards --test s_z woe::archons` (6), `--test a_c afr::deadly` (1), `--test tdm` (21), `cargo test --test rules_tests cr_601` (7, 4m29s build).
- Handoff checks deferred to CI: conformance, catalog scryfall, `state_edit`, and the Python observation checks. No card definition, observation, token or protocol surface changed, so they have nothing new to cover.

### Realign pass 1 — concept review on `a2b5b878f` applied in realign

- F1 (fix here, done): `can_pay_priced_spell` dropped its `help == Help::default()` switch to `can_pay_mana_and_life`; every cast now asks `payable_with_help_and_life` with `CostPermissionContext::from_help(help)` (default help builds the same `Pay { taps: None }` + life obligations). F3 (nit, done): `payable_with_help_and_life` doc says "a permanent proposed for sacrifice by the same payment".
- Checks passed after the edit (2026-12-03): `s_z woe::archons` (6), `a_c afr::deadly` (1), `tdm` (21), `rules_tests cr_601` (7).
- If `card-perf` shows `mark_help_taps` / `CoupledPayment::new` cost with default help, return early inside `payable_with_help_and_life`, not at callers.

## Review targets

- Plain casts, Bargain and printed additional sacrifices reach one payability owner (`payable_with_help_and_life`) at priority, with the cast's `spell_help` and life; met at the realign commit.

## Deferred findings

- **F2 — File Task / owned by MTG-675:** `can_pay_priced_spell` returns `can_forage` before `spell_help`, and `forage_objects` filters Food with `can_pay_with_mana_abilities`, so a forage spell under convoke/improvise/delve can be refused at priority although payment would finish. Needs MTG-675's unified graveyard reservations (forage + delve must not count the same cards). When it lands: forage calls the same `payable` closure with its Food as sacrifice and `can_pay_mana_and_life` loses its last spell-cast caller.
- **Note (Drop):** a spell with both a printed sacrifice and forage would take the forage path first; no such card exists.

## Author Synergies & Interaction Checks

Record and verify these multi-card interactions in Slice 1:
1. **Bargain + Delve + Tax (`Archon's Glory` + `Teval, Arbiter of Virtue` + `Elemental Bond` + `Plains` + `Hill Giant` in graveyard + opponent `Thalia, the Survivor`):** Manual and automatic payment both offer Bargain + Decline and complete with both `Toward::Bargain` and `Toward::Delve` on the receipt.
2. **Bargain + Treasure Sacrifice-Mana Conflict (`Archon's Glory` + `Teval` + `Treasure Token` + `Hill Giant` + opponent `Thalia`):** Unbargained cast succeeds; Bargain is withheld so the Treasure cannot pay both `{W}` and Bargain.
3. **Bargain + Improvise Same-Artifact Tap-Before-Sacrifice (`Archon's Glory` + tapped `Ironheart, Clever Champion` + `Plains` + untapped `Treasure Token` + opponent `Thalia`):** Bargain is offered and the Treasure taps for Improvise `{1}` before being sacrificed as the cast completes.
4. **Flashback + Bargain + Delve Self-Exclusion (`Iroh, Grand Lotus` + `Teval` + `Elemental Bond` + `Plains` + opponent `Thalia` + `Archon's Glory` in graveyard):** Uncastable alone; castable and bargainable once `Hill Giant` is in graveyard, never offering `Archon's Glory` itself for delve.
5. **Additional Sacrifice + Delve (`Deadly Dispute` + `Teval` + `Swamp` + `Gray Ogre` + `Hill Giant` in graveyard):** Unifies `CostComponent::Sacrifice` in `can_pay_priced_spell` onto the same `spell_help` path as Bargain.

## Card performance check — 2026-12-03

**Route `clean`.** Both default release benchmarks stayed within 0.1% of the branch base. The crowded Bargain board showed superlinear solver calls at priority and when building the sacrifice choices. The base produced the same counts at every size. This branch adds no cards. Further work on that inherited scaling belongs with engine-performance.

The base was `ac7e2ee22` (merge base with `origin/main`). The candidate used engine `0ce8ffd51` and stress recipe `e70192979`. Both builds used the same Apple M4 Max, rustc 1.98.1, locked dependencies and Cargo release profile. Each retired-instruction count comes from one invocation of the built binary under `/usr/bin/time -l`.

| Uninstrumented default workload | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 36,244,193,279 | 36,225,386,273 | −0.0519% |
| `bench_search` | 627,811,813,649 | 628,310,285,951 | +0.0794% |

Both step runs completed 512 games and 117,146 steps, with zero caps and digest `14376018159429316568`. Search matched every decision's action count and each seed's full score digest. Each seed had 40 decisions and zero cap hits.

| Search seed | Simulations | Matching BLAKE3 score digest |
| ---: | ---: | --- |
| 1 | 8,640 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

Ran `bench_states` with `--features benchmark` on both revisions using the same two recipes, `--sizes 4,8,16 --layers actions,step:cast,step:choice`. All 33 rows matched on work counters and output. The combined digest was `fd77ddab0b210745a253e5258073efb6f1e7e81f91f8d22be3e823cf7326a687`.

| Payment-solver calls on both revisions | N = 4 | N = 8 | N = 16 |
| --- | ---: | ---: | ---: |
| `bargain-forage`, all measured checkpoints | 0 | 0 | 0 |
| `bargain-delve-crowded`, enumerate priority actions | 4 | 12 | 36 |
| Cast Archon's Glory and offer Bargain | 4 | 8 | 12 |
| Accept Bargain and offer targets | 0 | 0 | 0 |
| Select target and offer sacrifices | 8 | 32 | 96 |
| Select sacrifice and advance payment | 13 | 31 | 69 |

Selecting the sacrifice visited 6, 11 and 22 solver states. Selecting the target checked 4, 8 and 16 payment plans on each revision. On this board Treasures can also pay mana, so both revisions reach the same payment decisions. The directed tests above cover the case where only Delve pays the tax. On `bargain-forage`, where solver counters stayed at zero, candidate whole-process counts including harness setup were 119,089,954, 124,062,311 and 132,690,978 instructions.
