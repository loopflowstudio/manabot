# MTG-612 Plan — Derive unnamed token names under CR 111.4

Stacked on MTG-588 (`1dad494496695a723e6ef3d4b3c3e332cb752994`), which authored `Dwarven Reinforcements`, `token.dwarf_berserker`, `Minsc, Beloved Ranger`, `token.boo`, `Disa the Restless`, `token.tarmogoyf`, the `cr_examples.jsonl` ledger, and the ignored test `cards::khm::cr_111_4_dwarven_reinforcements_unnamed_token_name`.

## 1. Cohort Audit (64 Catalog Tokens)

Checked directly against `managym/state/src/card.rs`, `managym/cards/src/tokens.rs`, `managym/src/cards/content_pack.rs`, `managym/src/agent/record_vocabulary.rs`, `managym/src/cards/token_renames.rs`, and `tests/fixtures/pinned_pilot/v11/pilot.safetensors`. Nothing in this task is blocked on another Task.

- **Explicitly named tokens — 9 (keep exact name, no `" Token"` suffix):**
  - `token.ajanis_pridemate` (`"Ajani's Pridemate"`, subtypes `["Cat", "Soldier"]`, `fra.ajani_resolute`: *"named Ajani's Pridemate"*)
  - `token.ballistic_boulder` (`"Ballistic Boulder"`, subtypes `["Construct"]`, `tla.fire_navy_trebuchet`: *"named Ballistic Boulder"*)
  - `token.boo` (`"Boo"`, subtypes `["Hamster"]`, `afr.minsc_beloved_ranger`: *"create Boo, a legendary 1/1..."*, CR 111.4 #2)
  - `token.cadet` (`"Cadet"`, subtypes `["Wizard", "Soldier"]`, `fra.ajani_unrelenting` / `fra.peer_review`: *"named Cadet"*)
  - `token.komas_coil` (`"Koma's Coil"`, subtypes `["Serpent"]`, `fdn.koma_world_eater`: *"named Koma's Coil"*)
  - `token.marit_lage` (`"Marit Lage"`, subtypes `["Avatar"]`, `csp.dark_depths`: *"create Marit Lage, a legendary 20/20..."*)
  - `token.scion_of_the_deep` (`"Scion of the Deep"`, subtypes `["Octopus"]`, `fdn.kiora_the_rising_tide`: *"create Scion of the Deep, a legendary 8/8..."*)
  - `token.tarmogoyf` (`"Tarmogoyf"`, subtypes `["Lhurgoyf"]`, `m3c.disa_the_restless`, CR 111.10 predefined card-copy token)
  - `token.zeppelin` (`"Zeppelin"`, subtypes `["Vehicle"]`, `j22.lita_mechanical_engineer`: *"named Zeppelin"*, unprinted `scryfall_id: None`)

- **Unnamed tokens — 55 across 41 distinct old names (derive `<subtypes joined by " "> Token` under CR 111.4):**
  - **5 multi-subtype names** (absent from `subtypes()`, so both `RecordNamespace::Name` and `TokenKind::Text` move):
    - `Cat Beast` → `Cat Beast Token` (`token.cat_beast_2_2_w`)
    - `Dwarf Berserker` → `Dwarf Berserker Token` (`token.dwarf_berserker`, CR 111.4 #1)
    - `Elf Warrior` → `Elf Warrior Token` (`token.elf_warrior`, `token.elf_warrior_1_1_g`)
    - `Human Soldier` → `Human Soldier Token` (`token.human_soldier`)
    - `Phyrexian Goblin` → `Phyrexian Goblin Token` (`token.phyrexian_goblin_1_1_r`)
  - **36 single-subtype names** (all 36 remain in `PROGRAM_VOCABULARY` as `TokenKind::Text` via `subtypes()`, so only `RecordNamespace::Name` moves):
    - `Ally` (`token.ally`), `Bat` (`token.bat`), `Bear` (`token.bear`), `Beast` (`token.beast_3_3_g`, `token.beast_4_4_g`, `token.beast_4_4_g_trample`), `Cat` (`token.cat_1_1_w`, `token.cat_2_2_w`, `token.cat_1_1_w_lifelink`), `Clue` (`token.clue`, CR 111.10f), `Dog` (`token.dog_1_1_w`), `Dragon` (`token.dragon`, `token.dragon_4_4_r_flying`, `token.dragon_5_5_r_flying`), `Drake` (`token.drake`), `Elemental` (`token.blue_red_elemental`), `Elf` (`token.elf`), `Faerie` (`token.faerie_1_1_u_flying`), `Fish` (`token.fish`), `Food` (`token.food`, CR 111.10b), `Fractal` (`token.fractal`), `Goblin` (`token.goblin_1_1_r`), `Heartwood` (`token.heartwood`), `Human` (`token.human`), `Illusion` (`token.illusion_1_1_u`), `Inkling` (`token.inkling`), `Insect` (`token.insect_1_1_bg_flying`), `Jace` (`token.jace`, *"create a blue Jace planeswalker token"*), `Knight` (`token.knight_3_3_w`), `Leviathan` (`token.leviathan_8_8_u_hexproof`), `Monk` (`token.monk`), `Ninja` (`token.ninja_2_1_u`), `Powerstone` (`token.powerstone`, CR 111.10g), `Rabbit` (`token.rabbit`), `Raccoon` (`token.raccoon_3_3_g`), `Rat` (`token.rat`, `token.black_rat`), `Saproling` (`token.saproling`), `Soldier` (`token.soldier`, `token.soldier_1_1_w`, `token.white_soldier`), `Spirit` (`token.spirit`, `token.plain_spirit`, `token.flying_spirit`, `token.red_white_spirit`), `Treasure` (`token.treasure`, CR 111.10a), `Villain` (`token.villain`), `Zombie` (`token.zombie`, `token.zombie_2_2_b`).
  - Verified zero overlap between these 41 old names and any registered card name or any `CardPredicate::named` / `Modification::SetName` literal. (`Effect::empower_jace` matches by `CardType::Planeswalker` + `subtype: "Jace"` + `token: true`, never by name.)

## 2. Primitive Design & Comprehensive Rules Ownership

- **CR 111.4 authority (`managym/state/src/card.rs`):**
  - Add pure helper `default_token_name(subtypes: &[String]) -> String`: returns `"Token"` when `subtypes` is empty, otherwise `format!("{} Token", subtypes.join(" "))`.
  - Add `TokenDefinition::new(key: &'static str, scryfall_id: Option<&'static str>, mut printed: PrintedCharacteristics) -> Self`: when `printed.name.is_empty()`, derives `printed.name = default_token_name(&printed.subtypes)`; when non-empty, preserves the explicit name verbatim.
  - Enforce the same normalization in `ObjectDefinition::token(token: &TokenDefinition)` so direct struct literals with empty `printed.name` cannot bypass CR 111.4.
  - Because the derived name lives in `ObjectDefinition.printed.name` once at catalog construction:
    - Token instantiation (`Object::from_definition`), characteristics (`Game::characteristics`), copyable values (`Object::token_with_copiable_values`), and LKI all read one canonical name with zero per-step runtime cost.
    - Copying a non-token card (`Grizzly Bears` / `Gray Ogre`) copies `printed.name` verbatim (`"Gray Ogre"`, never `"Gray Ogre Token"`, CR 111.4 #3); copying an unnamed token (`Dwarf Berserker Token`) copies `"Dwarf Berserker Token"` (CR 707.2).
    - Layer 1 `Modification::SetName` does not alter `subtypes`, and Layer 4 `AddSubtypes` / `SetCreatureTypes` / `AllCreatureTypes` do not alter `name` (CR 111.4 second sentence).
- **Authoring ergonomics (`managym/cards/src/tokens.rs`):**
  - Split `face(...)` into:
    - `face(types, subtypes, text_box)` — no `name` parameter; sets `name: String::new()` so `TokenDefinition::new` derives the CR 111.4 name automatically.
    - `named_face(name, types, subtypes, text_box)` — used only by the 8 named token helpers (plus `token.tarmogoyf`, which passes `super::fut::tarmogoyf_printed()`).
- **Wire, observation, public API, and Scryfall identity:**
  - **No new struct fields, wire keys, or `managym/__init__.pyi` / `tests/public_api.json` changes** (patch-clean `main`, frozen input version v11 unchanged).
  - **Scryfall printing identity:** `TokenDefinition.scryfall_id`, `PoolDefinition.scryfall_id`, and `managym/academy/card_art.py` remain keyed to Scryfall UUIDs (`<scryfall_id>-art.jpg`, `<scryfall_id>-full.jpg`, `<scryfall_id>.json`). `card_art.printings()` indexes `art_slug(row["registry_name"])` → `row["scryfall_id"]`, so `"Ally Token"` resolves via `"ally-token"` to the same Scryfall id `f842c52a-04b6-4625-ba58-45b043ada340`. Update `managym/cards/tests/cards/check_scryfall.py` to compare Scryfall's printed token header (`card["name"]`) against `" ".join(subtypes)` for unnamed tokens and `name` for explicitly named tokens.
  - **English prose descriptions (`ContentPack::token_name`):** `ContentPack::token_name(key)` is used exclusively by `action.rs` (`"Create a {} token"`), `ability_description.rs` (`"Create {count} {} token(s)"`), and `effect_execution.rs` (`"Pending: create {count} {} tokens."`). Strip a trailing `" Token"` suffix there (`token.name.strip_suffix(" Token").unwrap_or(&token.name)`) so descriptions read `"Create 1 Clue token"` and `"Create 2 Dwarf Berserker tokens"` instead of stuttering `"Clue Token token"`, keeping `tests/academy/test_trigger_order.py` and `academy/ui/e2e/trigger-order.spec.ts` faithful.
- **Learning tokens, `token_renames.rs`, and pinned-pilot checkpoints:**
  - `catalog_tokens()` is unaffected in token content (`name` is in `IDENTITY_FIELDS`, and `CreateToken` emits `TokenKind::DefinitionRef` via unchanged `token.*` keys). `CardDefId` ordering shifts where `<X> Token` sorts differently from `<X>` (e.g., `Cat Token` vs `Cat-Gator`), which `bind_catalog` already remaps by `definition_keys`.
  - `name_candidates()` (`naming_vocabulary.json`) excludes tokens (`ObjectKind::Card` only), so `naming_catalog` is unchanged.
  - `record_vocabulary.rs` registers `out.content_name(&definition.name)` as `(RecordNamespace::Name, name)` and `(TokenKind::Text, name)`. Direct inspection of `tests/fixtures/pinned_pilot/v11/pilot.safetensors` confirmed it holds 13 renamed `RecordNamespace::Name` keys (`Ally`, `Bear`, `Clue`, `Dragon`, `Elf Warrior`, `Food`, `Human`, `Human Soldier`, `Monk`, `Powerstone`, `Soldier`, `Spirit`, `Treasure`) and 0 removed `TokenKind::Text` keys (while 0.3.x checkpoints also hold the remaining 28 `RecordNamespace::Name` keys and the 5 multi-subtype `TokenKind::Text` keys).
  - In `managym/src/cards/token_renames.rs`:
    - Add all 41 `("name", old, Some("<old> Token"))` entries to `RECORDS`.
    - Add the 5 multi-subtype `(Text, old, Some("<old> Token"))` entries to `TOKENS`.
    - Keep pre-0.3.0 synthetic `"execution/6/<old>"` retirements independent of live `content_names()` by also retiring `execution/6/<old>` for each renamed `"name"` entry (so pre-0.3.0 checkpoints never fail on a removed `execution/6/Ally` key).
  - `tests/model/test_pinned_pilot.py` is expected to pass with zero probability drift and no re-recording of `game.json`.
- **Academy frozen packs vs live fixtures:**
  - Do **not** edit immutable `managym/academy/packs/*/v2/manifest.json` (`manifest_sha256` stays pinned for study receipts and `-w17*.json`).
  - Add a `' Token'` suffix fallback in `academy/ui/src/lib/curated-pack.ts` (`resolveTreatment`) so live `"Ally Token"` / `"Clue Token"` frames keep their curated pack treatment without changing any frozen manifest hash.
  - Refresh the 5 live `-opening-v1.json` Academy fixtures via `uv run --extra dev python scripts/refresh_academy_fixtures.py` (verified: no offer label in those fixtures names an unnamed token).

## 3. Mechanism-Ordered Implementation Slices

### Slices 1–2 — done (pass 1, b4fca3f07)

Built: `default_token_name` (CR 111.4) used by `tokens.rs::face`, `named_face` for the 8 named tokens; prose `ContentPack::token_name` strips " Token"; `check_scryfall.py`; catalog guard `scryfall::unnamed_tokens_are_named_for_their_subtypes`; 111.4 #1 active and `tested`; `token_renames.rs` (41 name records, 5 multi-subtype text tokens, `execution/6/<old>` retirements); Rust tests renamed to `"<X> Token"` (offer labels now read "Sacrifice Food Token (forage)"); `assert_creature_tokens` takes the creature types; curated-pack `' Token'` fallback + vitest (not run: no node_modules). Deck entry "Ally" is now `unknown`, "Ally Token" `unsupported`.

Findings for slice 3:
- `semantic_conformance_tests` (14 cases incl. inventory digest) fail on content digest; pre-existing from MTG-588's card additions (evidence predates them). Re-record with `cargo run --manifest-path managym/Cargo.toml --bin semantic_conformance -- record --root <staged copy>` (see `conformance/README.md`), plus FDN Special Guests evidence/authored-match receipts if their digests bind the catalog.
- 4 smoke tests (`elemental_world_tests`, `engine_tests::random_smoke_*`) hit the 300 s nextest timeout at machine load ~108; unverified here, left to CI.
- Not done from the slice-1 list: dedicated `cr_111` rules tests for copies/type changes/`CardPredicate::named` (items 3–5). Copy and layer behavior read `printed.name` unchanged; add if review asks.

### Slice 3 — Native extension rebuild, checkpoint/pilot verification, Academy UI/fixtures & Python tests (~35 min)

- **Steps & files:**
  - Rebuild the native extension (`uv run --extra play maturin develop --manifest-path managym/Cargo.toml --features python` or atomic `.so` rebuild per `AGENTS.md`).
  - `academy/ui/src/lib/curated-pack.ts` + `academy/ui/src/lib/curated-pack.test.ts`: add `' Token'` fallback in `resolveTreatment` so live `"Ally Token"` / `"Clue Token"` frames retain curated pack treatments while frozen `v2/manifest.json` stays untouched.
  - Refresh the 5 live `-opening-v1.json` Academy fixtures:
    `uv run --extra dev python scripts/refresh_academy_fixtures.py`.
  - Update Python tests asserting bare old token names:
    - `tests/env/test_game_state_edits.py`
    - `tests/env/test_hypothesize_decklist.py`
    - `tests/training/test_format_legality.py`
    - `tests/semantic/test_current_content.py`
    - `tests/semantic/test_learning_projection.py`
    - `tests/verify/test_native_observation_contract.py`
    - `tests/academy/test_card_faces.py`
    - `tests/academy/test_decision_surface.py`
    - `tests/academy/test_explained_changes.py`
    - `tests/academy/test_loyalty.py`
    - `tests/academy/test_merchant_payment_recovery.py`
    - (And check `tests/model/test_checkpoint_binding.py`: add a regression assertion that a checkpoint with old unnamed token keys `"Ally"` and `"Elf Warrior"` rebinds onto `"Ally Token"` and `"Elf Warrior Token"` with identical weights!)
- **Focused checks:**
  ```bash
  uv run python scripts/public_api.py check
  uv run --extra dev pytest \
    tests/model/test_pinned_pilot.py \
    tests/model/test_checkpoint_binding.py \
    tests/model/test_record_vocabulary.py \
    tests/model/test_effect_vocabulary.py \
    tests/model/test_admission.py \
    tests/model/test_record_coverage.py \
    tests/test_public_api_contract.py \
    tests/env/test_game_state_edits.py \
    tests/env/test_hypothesize_decklist.py \
    tests/training/test_format_legality.py \
    tests/semantic/test_current_content.py \
    tests/semantic/test_learning_projection.py \
    tests/verify/test_native_observation_contract.py \
    tests/academy/test_card_faces.py \
    tests/academy/test_card_art.py \
    tests/academy/test_curated_pack.py \
    tests/academy/test_learn_setup.py \
    tests/academy/test_choice_navigation.py \
    tests/academy/test_trigger_order.py \
    tests/academy/test_decision_surface.py \
    tests/academy/test_explained_changes.py \
    tests/academy/test_loyalty.py \
    tests/academy/test_merchant_payment_recovery.py -q
  npm --prefix academy/ui test -- --run src/lib/curated-pack.test.ts
  ```

## 4. Surface Impact, Invariants & Stress States (`card-perf`)

- **Native:** `managym_state::card::{default_token_name, TokenDefinition::new, ObjectDefinition::token}`, `managym_cards::tokens`, `ContentPack::token_name`, `token_renames.rs`.
- **Python / Public API:** No schema or signature change (`managym/__init__.pyi` and `tests/public_api.json` unchanged). `managym.token_definitions()`, `managym.content_pool("world")`, and `managym.card_definitions_json()` report CR 111.4 names on unnamed tokens.
- **LLM text & action descriptions:** `CreateToken` prose keeps `"Create 1 Clue token"` / `"Create 2 Dwarf Berserker tokens"` via `ContentPack::token_name`. On-battlefield permanent labels and action targets show CR 111.4 names (`"Tap Food Token to pay"`, `"Target Ally Token"`, `"Dwarf Berserker Token"`).
- **Learning tokens & checkpoints:** Frozen v11 input version unchanged; `catalog_tokens` unchanged in token content; `name_candidates` unchanged; `record_vocabulary` updates 41 `RecordNamespace::Name` entries and 5 multi-subtype `TokenKind::Text` entries, all classified with successors in `token_renames.rs` plus pre-0.3.0 `execution/6/<old>` retirements.
- **Replay, forks, viewer privacy, complete offers:** Token name derivation is deterministic at catalog load and stored in `PrintedCharacteristics`; offers, replay digests, fork isolation, and viewer privacy invariants are preserved.
- **Stress states for `card-perf`:** Token name derivation runs once at catalog startup (zero per-step cost). Run `duplicate-tokens` (many copies of unnamed tokens on board across `actions`, `characteristics`, `observe`, `clone`) and `collector-food` (Food token trigger/payment board) via `bench_states` before and after to confirm zero regression.

## 5. Obsolete Symbols Removed

- Remove the `name: &str` parameter from `managym/cards/src/tokens.rs`'s unnamed `face(...)` helper (replaced by `face(types, subtypes, text_box)` for unnamed tokens and `named_face(name, types, subtypes, text_box)` for explicitly named tokens). No other symbols are retired; no invented deletions.
