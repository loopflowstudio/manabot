# Planning Assumptions & Open Questions (`6ed387`)

1. **17Lands TRK PremierDraft trophy corpus availability (checked 2026-12-12):**
   - `draft_data_public.TRK.PremierDraft.csv.gz` is **HTTP 200** (37.4 MB, Last-Modified 2026-11-26) → we can validate `managym/cards/src/collation/trk.json` against 10,000 real unopened Arena packs via `scripts/cards/validate_collation.py --refresh --set trk`.
   - `game_data_public.TRK.PremierDraft.csv.gz` is **HTTP 404** (`game_data_public.TRK.PickTwoDraft.csv.gz` is HTTP 200, 6.8 MB, Last-Modified 2026-12-08; `game_data_public.TRK.TradDraft.csv.gz` is HTTP 200).
   - **Reversible assumption:** Re-check `game_data_public.TRK.PremierDraft.csv.gz` at Slice 6. If still 404, close cards + `trk.json` collation + `CLOSED_COLLATIONS` cleanly and leave `CLOSED_LIMITED_SETS` / `manabot/recipes/limited_pools.py` pending PremierDraft publication rather than silently substituting `PickTwoDraft` (which has 4-win trophies instead of 7-win trophies, unlike PremierDraft sets). If the operator wants TRK frozen from `PickTwoDraft` (like `spm`), that is a one-command follow-up.

2. **First printing set for Mikaeus, the Lunarch (`v11` vs `isd`):**
   - Scryfall earliest paper printing is `v11` (From the Vault: Legends, 2011-08-26, `#6`, `77976ca8-7c7a-469c-a99a-808de1b8bf71`), preceding `isd` (2011-09-30).
   - **Reversible assumption:** Author in new set file `managym/cards/data/v11.json` (`v11.mikaeus_the_lunarch`) and mount `mod v11;` in `managym/cards/tests/s_z.rs`, matching the repo's first-paper-printing rule (`managym/cards/AGENTS.md`).

3. **First printing for 1/1 blue Bird flying token (`token.bird_1_1_u_flying`):**
   - Earliest paper printing in Scryfall bulk is `mpr` #4 (`26e0e196-36e6-4d7a-a76b-1c2a18270267`, 2001-01-01), and `managym/tests/fixtures/scryfall_cards/mpr.jsonl` already exists in the repo.
   - **Reversible assumption:** Use `mpr` #4 as `scryfall_id` for `token.bird_1_1_u_flying` in `managym/cards/data/tokens.json`.

4. **Mogis, God of Slaughter entering-God prospective devotion (`024b90`):**
   - Open Task `024b90` owns prospective devotion during entry replacement effects (e.g., Purphoros / Mogis entering untapped under Authority of the Consuls at threshold devotion including itself).
   - **Reversible assumption:** Reuse `EffectValue::Devotion` identically to `ths.purphoros_god_of_the_forge`; do not shortcut `024b90` in this PR. Record `#[ignore = "024b90: ..."]` on the prospective-entry ruling witness if it reproduces `024b90`.
