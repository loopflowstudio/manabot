# Plan: Tune TLA Arena Collation and Color-Balanced Sampling to 17Lands

## Outcome & demo

Opened Arena packs for `tla` and `fra` (and all other collated sets, including `fin`) match 17Lands Premier Draft unopened packs without suppressing colorless commons or misallocating TLA's wildcard/foil-replacement rarity mix. Every column of `validate_collation.py --table --set tla --set fra` lands within `|z| < 2`, and `KNOWN_GAPS` in `tests/training/test_pack_collation.py` is deleted because all five named residuals (`tla` common/uncommon/land, `fra` five_color_commons, `fin` land) are resolved at their root causes.

**Headless acceptance check:**
```sh
uv run python scripts/cards/validate_collation.py --table --set tla --set fra
uv run python -m pytest tests/training/test_pack_collation.py
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --manifest-path managym/Cargo.toml -p managym collation
```
All columns for `tla` and `fra` in the validation table are within `|z| < 2`, all Rust collation tests pass in debug, and `tests/training/test_pack_collation.py` passes with `KNOWN_GAPS` removed.

## Root-cause findings (from probes)

1. **TLA Arena `wildcard` and `foilReplacement` rarity weights are wrong in MTGJSON `play-arena` (`taw/magic-search-engine/data/boosters/tla/play-arena.yaml`).**
   - Every other TLA suspect checked clean against Wizards' *"Collecting Magic: The Gathering | Avatar: The Last Airbender"*, Draftmancer's `TLABoosterFactory`, and 25,000–40,000 17Lands Arena packs:
     - `sourceMaterial` (TLE bonus sheet): `1/26` (`0.03846`) vs 17Lands `0.03912` (25k packs).
     - `uncommon` scene cards (4 cards): uniform with the other 106 uncommons on Arena (`0.03515` vs `0.03665` per card, ratio `0.959`), confirming Booster Fun scene treatments do not boost card weights on Arena.
     - `land` slot: `0.4979` basic / `0.5021` common dual (25k packs), exact 50/50 matching Wizards' article; non-land-slot lands (`Rumble Arena`, `White Lotus Hideout`, 7 rare lands, 6 TLE lands) appear at uniform rarity rates; 40,000-pack mean land is `1.2696` (chunks: `1.2780`, `1.2660`, `1.2613`, `1.2732`) vs analytical `1.2662` (`+1.3σ`).
     - `rareMythic`: `50:29` per-card ratio (`0.580`) vs 17Lands `0.576`.
   - Deconvolving the 6-cell joint `(C, U, RM)` distribution over 24,022 non-`sourceMaterial` 17Lands TLA packs rejects MTGJSON `play-arena` (`wildcard` 43/699/258, `foilReplacement` 546/373/81) at **χ² = 545.5** (`UU` z = -15.6, `CU` z = +12.4, `RMRM` z = +8.7). The joint distribution factorizes cleanly into two independent slots summing to `1.0000` each:
     - `wildcard`: `common 0.0419, uncommon 0.7497, rare_mythic 0.2084` → **`{"common": 42, "uncommon": 750, "rare_mythic": 208}`** (matching Wizards' published paper wildcard: `4.2%` common, `74.1%` + `<1%` scene uncommon ≈ `75%`, `19.3%` + ~`1.5%` boosterfun rare/mythic ≈ `20.8%`).
     - `foilReplacement`: `common 0.5806, uncommon 0.2802, rare_mythic 0.1391` → **`{"common": 580, "uncommon": 280, "rare_mythic": 140}`** (Arena shifted the foil-replacement slot rather than the wildcard slot).
   - Together these drop the 24,022-pack 6-cell **χ² from 545.5 to 0.20** (every cell within `|z| <= 0.27`), preserving the `50:29` rare:mythic per-card ratio inside `rare_mythic`.

2. **`draw_sheet` color balancing in `managym/src/format/collation.rs` suppresses colorless commons and over-constrains 5-common draws.**
   - Current code redraws `count` cards up to 64× until `colored.len() >= required.count_ones()` (5), contradicting its own comment that colorless cards keep their unconditioned rate.
   - Effects measured against 17Lands:
     - `fra` (`count=6`, 6 colorless commons including `Room of Refuge`): rejecting draws with `>= 2` colorless cards slashes `Room of Refuge` from `0.0945` to `0.0698` (`-25%`), driving `fra` `land` to `z = -2.6`.
     - `fra` SPG packs (`count=5`, 1/55 of packs): rejecting draws with `>= 1` colorless card forces 0% colorless commons and 100% 5-color coverage, whereas 17Lands (10,000 packs) shows `five_color_commons = 0.9944` (`56/173` SPG packs miss a color) and unconditioned colorless rate (`0.5658` vs `0.5670`), driving `fra` `five_color_commons` to `z = +5.3`.
     - `fin` (`count=6,7`, 10 colorless commons including 2 common lands): slashing colorless draws drops common-sheet lands from `0.1855` to `0.1542`, causing `KNOWN_GAPS[("fin", "land")] = -4.4`.
     - `tla` (`count=6,7`, 6 colorless commons including `Rumble Arena`): drops `Rumble Arena` from `0.0932` to `0.0901`, compounding `tla` `land` `-3.6`.
   - **Chosen mechanism (sheet-local, no schema change):**
     - Partition sheet cards into colorless (`colors & ALL_COLORS == 0`) and colored (`colors & ALL_COLORS != 0`). Let `req_bits = required.count_ones() as usize`.
     - When `count > req_bits` (all standard 6+ common draws): cap colorless count at `max_cl = (count - req_bits).min(cl_cards.len())` (or `count - req_bits` if `allow_duplicates`) and sample `k_cl ~ Binomial(max_cl, min(1.0, (count * w_cl / w_tot) / max_cl))`, drawing `k_cl` colorless cards by weight and `count - k_cl >= req_bits` colored cards conditioned on covering all `required` colors (64 attempts + existing one-per-color fallback). This provably preserves `E[k_cl] == count * w_cl / w_tot` while guaranteeing 100% color coverage.
     - When `count <= req_bits` (tight draws such as `fra` SPG 5-common packs): sample `count` cards once unconditioned to keep colorless cards at their exact rate, then sample the remaining `ccount = count - drawn.len()` colored cards to cover `min(req_bits, ccount)` distinct required colors (64 attempts + fallback).
     - Passed over: pack-level cross-sheet color balancing (would couple sheets across `draw_pack` and complicate the collation model for a `<0.001` difference on `fra` `five_color_commons`; sheet-local already brings `fra` `five_color_commons` to `E[z] = +0.4`).

## Source of truth & affected surfaces

- **Generator & overrides:** [scripts/cards/refresh_collation.py](file:///Users/jack/src/manabot.b87a54-tune-tla-arena/scripts/cards/refresh_collation.py)
  - Extend `OVERRIDES` handling in `build_booster` to accept `"rarity_weights": {"common": int, "uncommon": int, "rare_mythic": int}` (rescaling each rarity bucket with exact integer `math.lcm` and GCD reduction via `reduce_weights`, preserving within-bucket relative weights and keeping the output JSON schema unchanged).
  - Add `("tla", "arena", "wildcard")` and `("tla", "arena", "foilReplacement")` entries with inline citations to Wizards' *"Collecting Avatar"*, Draftmancer's `TLABoosterFactory`, and the 24,022-pack 17Lands joint deconvolution.
  - Record `meta["version"]` and `meta["date"]` from the fetched MTGJSON payload in `source` (rather than stamping hardcoded stale constants when MTGJSON's daily snapshot advances; live MTGJSON `5.3.0+20261206` has identical TLA cards and booster weights to `5.3.0+20261205`).
- **Checked-in collation data:** [managym/cards/src/collation/tla.json](file:///Users/jack/src/manabot.b87a54-tune-tla-arena/managym/cards/src/collation/tla.json) (regenerated via `refresh_collation.py --set tla`; `fra.json` and the other 4 sets need no JSON edits).
- **Native sampler:** [managym/src/format/collation.rs](file:///Users/jack/src/manabot.b87a54-tune-tla-arena/managym/src/format/collation.rs)
  - Update `draw_sheet`'s `balance_colors` branch and add Rust unit tests for exact colorless marginal preservation and tight (`count <= req_bits`) balanced draws.
  - Rebuild `managym` Python extension (`maturin build --release`, atomic `.so` replacement) because `collation/*.json` is embedded via `include_str!`.
- **Validation & tests:** [tests/training/test_pack_collation.py](file:///Users/jack/src/manabot.b87a54-tune-tla-arena/tests/training/test_pack_collation.py)
  - Delete `KNOWN_GAPS` and `GAP_SLACK`; enforce `abs(z) <= Z_LIMIT` uniformly across all 6 sets × 10 metrics.
- **Unchanged surfaces:** `tests/fixtures/collation/17lands_p1p1_sample.json` (frozen 10k-pack aggregate), `managym/cards/src/collation.rs` / `managym/state/src/collation.rs` (schema v1 unchanged), `ContentPack::content_digest()`, `CardDefId` ordering, `tests/public_api.json`, and Academy fixtures.

## Boundaries & security

- **Determinism & RNG:** Per-pack `ChaCha8Rng::seed_from_u64(seed)` with `set_stream(index)` stays deterministic and prefix-stable (`open_packs(seed, 6)` remains a prefix of `open_packs(seed, 24)`). Exact cards drawn for a given seed change for color-balanced sets (expected for a sampler/collation fix); no test or conformance fixture pins raw pack contents.
- **Numerical safety:** `rarity_weights` rescaling uses Python arbitrary-precision integers + GCD reduction; verify all emitted sheet weights fit well within `u64` and `sum(weights)` cannot overflow `u64` in Rust (`check()` and existing Rust feasibility tests guard non-zero weights and sums).
- **Sampling variance note:** The frozen 10k `tla` fixture (`17lands_p1p1_sample.json`) has `land = 1.2780` (`+1.6σ` above the 40k 17Lands mean `1.2696`), so analytical `1.2662` has expected 5k-vs-10k `z ≈ -1.4`. Do not cherry-pick weights or seeds to game `seed=1`; verify both `--packs 5000` (default) and `--packs 20000` to confirm unbiased asymptotic fit.
- **Security:** No auth, secrets, or untrusted input paths change; `lf security-review` is not needed.

## What goes

- Delete `KNOWN_GAPS` and `GAP_SLACK` (and their exemption branch) from `tests/training/test_pack_collation.py`.
- Exclusions: Do not modify `tests/fixtures/collation/17lands_p1p1_sample.json`, `fra.json`, or any non-TLA collation JSON. Do not touch `ContentPack` definitions or public API signatures.

## Passes

1. **Pass 1 — Fix `draw_sheet` color balancing + TLA overrides, regenerate `tla.json`, rebuild extension, and verify against 17Lands.**
   - Update `managym/src/format/collation.rs::draw_sheet` (mean-preserving colorless draw for `count > req_bits`; unconditioned colorless + distinct-color draw for `count <= req_bits`) and add focused Rust unit tests.
   - Update `scripts/cards/refresh_collation.py` (`rarity_weights` override support, TLA `wildcard` and `foilReplacement` entries with cited evidence, truthful `meta` version/date) and regenerate `managym/cards/src/collation/tla.json`.
   - Rebuild the `managym` Python extension (`CARGO_BUILD_JOBS=2` + atomic `.so` swap).
   - Run `uv run python scripts/cards/validate_collation.py --table` (all 6 sets, verifying every `tla` and `fra` column is within `|z| < 2`, plus `--packs 20000` sanity check).
2. **Pass 2 — Remove `KNOWN_GAPS` and run full debug Rust + Python validation.**
   - Delete `KNOWN_GAPS` and `GAP_SLACK` from `tests/training/test_pack_collation.py`.
   - Run `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --manifest-path managym/Cargo.toml -p managym collation`, `cargo check -p managym --features python`, and `uv run python -m pytest tests/training/test_pack_collation.py tests/infra/test_card_coverage_audit.py`.
