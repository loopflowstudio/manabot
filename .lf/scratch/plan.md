# MTG-767: Replace prior creature types when The Mechanist animates an artifact token

## The rule and where it applies

CR 205.1b separates three wordings. Card definitions pick the modification by wording:

| Printed wording | Prior creature types | Modification | Cards |
| --- | --- | --- | --- |
| "becomes a [creature type] artifact creature" | replaced | `SetCreatureTypes` | `usg.chimeric_staff` (already), `tla.the_mechanist_aerial_artisan`, `vow.sanguine_statuette` |
| "in addition to its other types" / "It's still a [type]" | kept | `AddSubtypes` | Voldaren Bloodcaster's Bat, The Lonely Mountain, Treetop Village, Svogthos, Crawling Barrens, Enter the Avatar State, Beorn |
| "becomes a [creature type]" with no retention clause | replaced | `SetCreatureTypes` | Biolume Egg, Kellan |

The Mechanist and Sanguine Statuette are the only two catalog cards on the first row still using `AddSubtypes`. Both move in this Task: they share the rule, and each `ContentPack.content_digest` move costs a full receipt refresh. Sanguine Statuette is reachable with a prior creature type through a token copy (`fin.rs` "Create a token that's a copy of target artifact, creature, or land") that The Mechanist animated before a Blood sacrifice: it must end as a Vampire, not a Construct Vampire.

## Outcome & demo

When `The Mechanist, Aerial Artisan` activates `{T}: Until end of turn, target artifact token you control becomes a 3/1 Construct artifact creature with flying`, the target replaces any existing creature types with `Construct` while retaining its prior card types and non-creature subtypes (CR 205.1b). A Thopter artifact creature token becomes a 3/1 flying `Artifact Creature — Construct` (no longer a `Thopter`); a Clue token becomes a 3/1 flying `Artifact Creature — Clue Construct`; both revert at cleanup.

**Headless acceptance check (from `managym/`):**

```bash
CARGO_BUILD_JOBS=2 cargo nextest run -p managym-cards --test tla --test-threads 2 \
  -E "test(=tla::the_mechanist_replaces_the_creature_type_of_a_thopter) | test(=tla::the_mechanist_makes_clues_and_flies_them_until_end_of_turn)"
CARGO_BUILD_JOBS=2 cargo nextest run -p managym-cards --test vow --test-threads 2 \
  -E "test(=vow::sanguine_statuette_replaces_a_prior_creature_type_with_vampire)"
```

Both tests run un-ignored and pass in debug, alongside refreshed live Academy opening fixtures and new active semantic-kernel, authored-match authority, and authored-match parity receipts verified against the rebuilt native extension.

## Source of truth & affected surfaces

**Canonical definition:** `the_mechanist_aerial_artisan()` in `managym/cards/src/tla.rs`.
- Replace `Modification::AddSubtypes(vec!["Construct".into()])` with `Modification::SetCreatureTypes(vec!["Construct".into()])`.
- Keep `Modification::BecomeCreature`, `Modification::SetBasePt { power: Some(Fixed(3)), toughness: Some(Fixed(1)) }`, and `Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))`.

**Second definition, same rule:** `sanguine_statuette()` in `managym/cards/src/vow.rs` ("become a 3/3 Vampire artifact creature with haste"): replace `becomes(Modification::AddSubtypes(vec!["Vampire".into()]))` with `becomes(Modification::SetCreatureTypes(vec!["Vampire".into()]))`. Add `vow::sanguine_statuette_replaces_a_prior_creature_type_with_vampire` in `managym/cards/tests/cards/vow.rs`: a Sanguine Statuette that already has a creature type (a token copy The Mechanist made a Construct this turn) becomes a 3/3 Vampire and is no longer a Construct. The existing `sanguine_statuette_may_become_a_hasty_vampire_when_blood_is_sacrificed` keeps passing unchanged.

**Probed engine & observation semantics (no engine/state/schema changes needed):**
- `managym/src/flow/layers.rs` (`Operation::Modify(Modification::SetCreatureTypes)`): sets `view.creature_types_set = true`, clears `CreatureTypes::All`, retains non-creature subtypes via `!is_creature_type(s)` (`Clue` is `Artifact`, `Thopter` and `Construct` are `Creature` in `managym/state/src/subtype.rs`), appends `"Construct"`, and strips creature types from `details.added_subtypes`.
- `finish_object` (`layers.rs`) and `observation.rs`: project `PermanentData.creature_types = Some(vec!["Construct"])` while `PermanentData.temp_subtypes` remains empty (`set, not added`, matching `managym/cards/tests/cards/lci.rs`).
- Shared-effect projection (`observation.rs`), v11 tensor encoding (`observation_encoder.rs`), LLM text (`manabot/semantic/text_observation.py`), heuristic subtype checks (`heuristic/combat.rs::has_subtype`), record vocabulary (`record_vocabulary.rs`), ability descriptions (`ability_description.rs`), and observability guards (`observability.rs`) already handle `SetCreatureTypes`. No policy input version, world version, or `tests/public_api.json` change is needed.

**Affected consumers when `ContentPack.content_digest` moves:**
- **Card behavior tests (`managym/cards/tests/cards/tla.rs`):**
  - `the_mechanist_makes_clues_and_flies_them_until_end_of_turn`: update the stale `temp_subtypes` check to assert `observed(&s, clue).creature_types == Some(vec!["Construct".into()])` and `observed(&s, clue).temp_subtypes.is_empty()`, and assert `Construct` clears and `Clue` remains after cleanup (`creature_types.is_none()`).
  - `the_mechanist_replaces_the_creature_type_of_a_thopter`: remove `#[ignore = "MTG-767: ..."]` after pinned consumers are refreshed and verified; also assert observation parity (`creature_types == Some(vec!["Construct".into()])`, `temp_subtypes.is_empty()`) and cleanup expiry back to a 1/1 `Thopter` with `creature_types.is_none()`.
- **External scenario ledger (`managym/tests/fixtures/external_scenarios.jsonl`):** lines 65–66 already bind both XMage tests (`test_BecomeArtifactCreature_TheMechanistAerialArtisan_1` and `_2`) to those exact Rust test names with `status: "tested"`; no edit required.
- **Native extension:** rebuild release wheel from `managym/` via `uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels` and atomically install `_managym.cpython-313-darwin.so` in `managym/` before refreshing Python-driven fixtures and receipts.
- **Five live Academy opening fixtures** (refreshed in place from their recorded offers via `uv run --no-sync --extra dev python scripts/refresh_academy_fixtures.py`):
  - `managym/academy/fixtures/learn-demo-opening-v1.json`
  - `managym/academy/fixtures/precision-demo-opening-v1.json`
  - `managym/academy/fixtures/precision-mana-demo-opening-v1.json`
  - `managym/academy/fixtures/convoke-demo-opening-v1.json`
  - `managym/academy/fixtures/choice-navigation-opening-v1.json`
  - Offer labels, decision revisions, and command counts must remain identical; any label mismatch fails the refresh script.
- **Active conformance & authored-match parity receipts** (match-state hash v42 includes `content_digest`; previous `valakut-other-mountains` receipts stay frozen as history):
  - `conformance/semantic-kernel-w17-v6/evidence-artifact-creature-types.json` (generated from a staged copy of `manifest.json` + Phase matrix via `cargo run --manifest-path managym/Cargo.toml --bin semantic_conformance -- record --root <staged-dir>`), pinned in `managym/tests/semantic_conformance_tests.rs`. All 14 cases must keep their 2,810 commands and outcomes.
  - `conformance/authored-match-w17-v2/release-stack-ur-vs-gw-seed-0-artifact-creature-types.json` (generated via `uv run --no-sync --extra dev python scripts/generate_authored_match_receipt.py`), pinned in `conformance/authored_match_receipt.py`. Must keep its 174 Commands, offers, presentation events, and winner.
  - `conformance/authored-match-parity-w17-v2/release-live-headless-replay-seed-0-artifact-creature-types.json` (generated via `uv run --no-sync --extra dev python -m conformance.authored_match_parity write`), with `RECEIPT_PATH`, `AUTHORITY_SHA256`, and `TERMINAL_STATE` updated in `conformance/authored_match_parity.py`. Must keep 1,050 viewer comparisons in agreement.
  - `conformance/README.md`: document the new active `artifact-creature-types` receipt set.

**Absent / error states:**
- Any stale Academy fixture fails `replay_checked_prefix` with content/state mismatch; any offer-label drift aborts `refresh_academy_fixtures.py`.
- Any unrefreshed conformance or parity pin fails `semantic_conformance_tests`, `tests/academy/test_authored_match_authority.py`, or `tests/academy/test_authored_match_parity.py`.
- Old replays bound to the prior `content_digest` diverge cleanly on digest verification without mutating frozen history.

## Boundaries & security

- **Performance & budget:** `The Mechanist, Aerial Artisan` does not appear in `bench_search`, `bench_steps`, semantic-kernel decks, or the authored UR-vs-GW matchup, and `SetCreatureTypes` runs in the same layer pass as `AddSubtypes`. `managym/perf/baseline.json` stays untouched.
- **Resource limits:** Run Cargo checks with `CARGO_BUILD_JOBS=2` and nextest with `--test-threads 2`. No training runs or full-size workloads.
- **Security:** No auth, secrets, outbound network calls, or untrusted input paths change; `lf security-review` is not required.

## What goes

- Removed: `Modification::AddSubtypes(vec!["Construct".into()])` on `the_mechanist_aerial_artisan()` in `managym/cards/src/tla.rs`, the stale `temp_subtypes.contains(&"Construct".into())` assertion in `the_mechanist_makes_clues_and_flies_them_until_end_of_turn`, and `#[ignore = "MTG-767: animation keeps the token's prior creature type"]` on `the_mechanist_replaces_the_creature_type_of_a_thopter`.
- **Exclusions (never modify):**
  - Prior frozen receipts (`evidence-valakut-other-mountains.json`, `*-valakut-other-mountains.json`, earlier w17/w15 fixtures, `tests/fixtures/`).
  - `managym/perf/baseline.json`, `tests/public_api.json`, `managym/state/`, `managym/src/`.
  - Cards whose text says "in addition to its other types" or "It's still a [type]" keep `AddSubtypes` (see the rule table).

## Passes

### Pass 1: Switch The Mechanist to `SetCreatureTypes`, refresh pinned consumers, and un-ignore the witness

0. Sync `origin/main` before step 3. The receipts bind `content_digest`, so any card change that lands on `main` after they are recorded forces a second recording; if `main` has replaced `valakut-other-mountains` as the active set, freeze that newer set instead.
1. Edit `the_mechanist_aerial_artisan()` in `managym/cards/src/tla.rs` to use `Modification::SetCreatureTypes(vec!["Construct".into()])`, and `sanguine_statuette()` in `managym/cards/src/vow.rs` to use `Modification::SetCreatureTypes(vec!["Vampire".into()])`, with the new vow test.
2. Update `the_mechanist_makes_clues_and_flies_them_until_end_of_turn` in `managym/cards/tests/cards/tla.rs` to check `observed(&s, clue).creature_types == Some(vec!["Construct".into()])`, `temp_subtypes.is_empty()`, and cleanup restoration (`Clue` kept, `Construct` and `creature_types` cleared).
3. Rebuild the release native extension from `managym/` and install `_managym.cpython-313-darwin.so` atomically.
4. Refresh the 5 Academy fixtures via `uv run --no-sync --extra dev python scripts/refresh_academy_fixtures.py`.
5. Record the new `artifact-creature-types` active receipts for semantic-kernel conformance, authored-match authority, and authored-match parity, updating `managym/tests/semantic_conformance_tests.rs`, `conformance/authored_match_receipt.py`, `conformance/authored_match_parity.py`, and `conformance/README.md`.
6. Verify pinned consumers (`semantic_conformance_tests`, `external_scenarios_ledger`, `tests/academy/test_learn_setup.py`, `tests/academy/test_choice_navigation.py`, `tests/academy/test_authored_match_authority.py`, `tests/academy/test_authored_match_parity.py`, `tests/model/test_record_coverage.py`).
7. Remove `#[ignore = "MTG-767: ..."]` from `tla::the_mechanist_replaces_the_creature_type_of_a_thopter` and add observation + cleanup expiry assertions (reverts to 1/1 `Thopter` without `Construct`).
8. Run formatting (`cargo fmt --manifest-path managym/Cargo.toml --all -- --check`), `cargo clippy --manifest-path managym/Cargo.toml -p managym-cards --all-targets -- -D warnings`, the `tla` and `vow` card test binaries + `external_scenarios_ledger` + `semantic_conformance_tests` in debug, and `uv run --no-sync python scripts/verify_plan.py run`.

## Deferred findings

- Academy's frontend carries `creature_types` and `temp_subtypes` in `academy/ui/src/lib/types.ts` and renders neither, so a person watching sees no type-line change when a Thopter becomes a Construct. The policy tensor and LLM text do show it. Separate outcome (Academy type line); this diff does not touch the frontend.
- "Becomes" is one effect with one target and one timestamp in the rules; card definitions spell it as three or four `Effect::until_end_of_turn` calls repeating the target spec (19 `BecomeCreature` cards, a local `becomes` closure in `vow.rs`). This diff neither adds to nor edits that shape.
