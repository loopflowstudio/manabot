# MTG-767 — Artifact creature types

The Mechanist, Aerial Artisan turns an artifact token you control into a 3/1 flying Construct until end of turn. Under CR 205.1b, a Thopter loses its creature type and a Clue keeps its artifact subtype. Cleanup restores each token's original characteristics. Sanguine Statuette uses the same wording when a Blood sacrifice makes it a 3/3 Vampire artifact creature with haste.

## Implementation

- In `managym/cards/src/{tla,vow}.rs`, both abilities use `BecomeCreature` and `SetCreatureTypes`. The existing layer implementation replaces creature subtypes and preserves other subtypes. The observation exposes the replacement in `creature_types`. Explicit type-retention clauses on other cards continue to use `AddSubtypes`.
- The Clue and Thopter tests in `managym/cards/tests/cards/tla.rs` are the XMage witnesses named in `managym/tests/fixtures/external_scenarios.jsonl`. They check type, stats, flying, observation and cleanup. The VOW regression copies Sanguine Statuette with Relm's Sketching, animates the copy with The Mechanist, then sacrifices Blood. Only Vampire remains. Both replacement regressions failed on the old definitions.
- Five Academy opening fixtures were refreshed from their recorded offers. The active semantic-kernel, authored-match authority and authored-match parity receipts use the suffix `artifact-creature-types`. The corpus directories are listed in `conformance/README.md`. Previous receipts remain frozen. See `questions.md` for scope and compatibility decisions.

## Verification

The implementation checks covered commit `63aaa4f7b8` against pass base `dfc6ee70e2dd8f8f30fd3f76d84d88896365c1e7`.

- The diff verifier passed 853 card tests, 23 semantic conformance tests and 235 Python tests. The external scenario ledger passed. Five targeted Academy and vocabulary test files passed 52 tests.
- All 14 semantic cases preserved their 2,810 commands and outcomes. The authored match preserved its 174 Commands, offers, events and winner across 1,050 viewer comparisons. The five Academy openings changed only catalog-bound hashes and IDs.
- Rust formatting and `cargo check -p managym-cards` passed. Strict Clippy on the TLA and VOW test targets stopped in unchanged `managym-state` code on `large_enum_variant` and `should_implement_trait`. Full lint and release-profile checks remain for CI or review.

The compress pass shared The Mechanist's target selector and reused each Clue observation. The card crate check, four card tests, frozen replay and catalog digest check all passed.

To exercise both cards and the active evidence together, run from `managym/`.

```sh
CARGO_BUILD_JOBS=2 cargo nextest run -p managym -p managym-cards \
  --test tla --test vow --test semantic_conformance_tests --test-threads 2 \
  -E 'test(tla::the_mechanist_) | test(vow::sanguine_statuette_) | test(=frozen_ur_vs_gw_5eed) | test(=frozen_case_inventory_covers_the_complete_manifest_and_evidence)'
```

## Deferred finding

Academy's frontend carries `creature_types` and `temp_subtypes` in `academy/ui/src/lib/types.ts`. Displaying the changed type line in the browser is a separate UI change. The policy tensor and LLM text already expose the replacement.
