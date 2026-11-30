# MTG-539 — Real games to verified tactical positions

## Outcome

One command turns high-level games into candidate lethal positions and
reports where reconstruction or proof fails.

```sh
uv run python -m manabot.tactics.ingest run --source 17lands --set TLA \
  --rank mythic --max-bytes 6000000 --out .runs/tactics-ingest
uv run python -m manabot.tactics.ingest verify \
  --set TLA \
  .runs/tactics-ingest/positions/tla_0fd353e6197f1788_t6.json
```

The ingester writes `candidates.jsonl`, `gaps.json`, and `positions/<name>.json`.
Keep the source facts and missing information in `ExtractedTurn` and engine
evidence in `Verification`. The shared MTG-535 `Position` and `prove` own
controls. Training, Rust rules, and suite admission are outside this change.

## Passes

1. 17Lands lethal turns to verified positions — `4df6f11cf`.
2. Cached Pro Tour coverage, mixed-source run and catalog survey — `bb89d8f90`.
3. Cached reruns, suite verdicts and [scale-up report](../experiments/reports/pro_game_ingest.md) — `271bd604b`.
4. Earlier tactics, honest boards, shared suite verdict, and adaptive
   defense check — `6f47603d3`. Nine corrected outputs passed suite validation.
5. Source-ranked completions, response and difficulty gates, and draw budgets — `07d6c783d`, `37fd87d5e`.
6. Bounded ranked search, CLI-owned Limited format, and separate draw probe — `1655e6231`.
7. Distinct timed completions, reserved defense checks, and first-deal timeout stop — `f9ab393b9`.
8. One two-sided proof, early refutation, explicit validation mode, and bounded payment search — `d927070f0`.

9. **Next: library-order soundness and boundary drifts** (concept review
   of `854d0b982`, headless picks 2a and 3a; alternatives 2b widen
   `probe_draws()` into a separate `probe_library()` DFS, 2c always prove
   eight deals, passed over for cost and because `prove()` already holds
   the full two-sided certificate):
   - f1: `probe_draws()` checks only `turn_history.cards_drawn`, so
     non-draw library access (Accumulate Wisdom, Master Piandao, scry,
     surveil, mill) is accepted on one deal. Repro from the review: an
     Accumulate Wisdom prelude wins on seed 0, `prove(pos, 4)` raises
     `ChoiceError`, and `validate(mode="reconstructed")` accepts with
     `DrawProbe(draws_possible=False, nodes=90)`. It also spent 14,640
     extra nodes over the eight outputs (6,075 vs 46 on
     `tla_61bf358b656e4ff5_t7`). Record `Proof.library_accessed` inside
     `prove()` from library zone counts against the post-injection start
     (allowing the villain's draw on each crossed turn), `known_library`,
     `cards_drawn`, and SCRY decisions, including prelude steps. Confirm
     seven more deals only when it is true. Delete `DrawProbe`,
     `probe_draws()`, `Play.drew`, `track_draws`, `step_position()`,
     `has_draw()`, `enable_presentation()` use, `draw_limit` and the 3/4
     budget split; restore `commit(play, index)`. Add the Accumulate
     Wisdom regression (must fail with `probe_draws()` restored).
   - f2: drop `Verification.prelude_length`; it always equals
     `tested_move` under the win-only schema. Update `docs/evaluation.md`.
   - f3: catch `NodeLimit` before `(ValueError, AgentError)` in
     `verify_completion()` so a timeout reports `adversary_incomplete`;
     have `confirm_deals()` reuse `prove_deals()` and score
     `heuristic_solved` over the proved deals as `ladder.py` does; make
     `validate(mode="reconstructed")` require `deck_format`.
   - Then rerun the cached 6 MB funnel and offline `ingest verify --set
     TLA` on the eight outputs; record nodes and wall time in the report.
   This pass teaches whether any of the eight outputs depends on library
   order beyond the two that draw (`tla_a1d7587bc439f21e_t6`,
   `tla_e8edb245bc9b9e4f_t6`).

At ship review, confirm the position file contract (1a: format-neutral
`Position`, `ingest verify --set`; alternative 1b: a validated format field
on `Position`) before publication; it is irreversible once digests publish.
Source rows retain the Limited set. Offline verification takes `--set`.

## Deferred findings

- **Constructed formats** (review q3, pick 3a): `ingest_format(None)`
  defaults to TLA Limited and `deck_format` is typed `Limited` in
  `play.py`/`ladder.py`/`validation.py`. Widen to `managym.format.Format`
  when a Constructed source supplies complete entry snapshots.

- **Flat MC coupled mana payment OOM** (review f4), a separate engine
  Task: when Plains was played before Jet's Brainwashing on
  `tla_a1d7587bc439f21e_t6`, `ingest verify` Flat MC entered native
  coupled payment search (`managym/src/flow/mana*`) and grew to about
  14 GB RSS in 10 minutes. Repro: reverse `37fd87d5e`'s land-order
  restriction and run `ingest verify` on that file. This needs a Rust fix,
  which falls outside this Task.

- **Review f4 extras** for the same cleanup PR below: `back_faces` keys
  on an English reason string (`reconstruct.py:61`); `hero_cards_outside_deck`
  drops the card name (`reconstruct.py:311`).
- **Choice/action and Position shell cleanup** (review f6), one small PR
  after MTG-535 and MTG-539 land: move `choice_for_offer` beside
  `resolve_choice` in `choices.py` (removing `turn_search.py`'s reverse
  table), let `play.py` build from a root board spec so `reconstruct()`
  drops its placeholder `Position(win=(Pass(),), traps=((Pass(),),))`,
  and let
  `reconstruct()` emit `missing_entry_snapshot` for coverage rows instead
  of `coverage.py:367` stamping it unconditionally.

## Evidence

- Pass 8 kept the funnel at 921 games, 109 turns, 34 reconstructions, 12
  consistent replays, and eight byte-identical positions in 354.58 seconds
  wall and 139.03 seconds user CPU. All eight passed offline verification.
  The proof used 27,123 nodes across 22
  retained deals, down from 27,870 with the previous shared proof.
  `tla_addf8b510e1ac5f0_t6` returned `win_failed` at cut 0 in 1,163 nodes.
  The greedy-block budget regression and payment regression failed with
  their old behavior restored. Twenty-four focused checks passed, including
  the synced suite admission digest check. See the
  [report](../experiments/reports/pro_game_ingest.md) and
  `.runs/mtg539-deviations.ORNpxE/`.
- Pass 7's three regressions failed with their old implementations restored.
  Eleven focused checks passed. The cached rerun kept the same funnel of
  921 games, 109 turns, 34 reconstructions, 12 consistent replays, and eight
  verified positions. The synced two-seat proof code and the budget and
  deduplication changes ran together in 698.35 seconds wall and 151.11 seconds
  user CPU. All eight passed offline verification with forced responses on
  deal 0. The funnel, replay audit, and verifier logs are in
  `.runs/mtg539-distinct.qegaQH/`.
  The general Crashing Wave ordering ran out of nodes before its first win
  in pass 6. Deduplication after a win leaves that search problem in place.
- Pass 6 kept the same eight positions in 97.28 seconds wall and 88.29
  seconds user CPU, down from 368.72 and 197.13 seconds in pass 5 on the
  shared host. All eight passed offline and held against all searched
  defenses on deal 0. The new files match the pass 5 files after removing
  `limited_set`. General ordering exhausted the search budget on the
  Crashing Wave turn, so variable creature target ordering still applies.
  See `.runs/mtg539-ranked.GtvZ7G/` and the [report](../experiments/reports/pro_game_ingest.md).
- Before the latest MTG-535 sync, the checked-in suite admission test reported
  a stale digest for `blocking/block_to_preserve_life`. The baseline
  schema at `0d551b9c4` and the pass 6 schema produced the same serialized
  position and digest. The authored suite and its admissions belong to MTG-535.
- Pass 5 reran the 6 MB cache in `.runs/mtg539-faithful.AEZRGY/`.
  It kept 109 turns from 921 games, reconstructed 34, replayed 12 and
  emitted eight. All eight passed offline verification and held against
  the searched defenses. All eight replays matched the recorded blockers
  and six matched final life.
  Crashing Wave used X=2 and Razor Rings hit Dragonfly Swarm. The recorded
  War Balloon activation blocked one former output. The two 10/32
  random-solve lines stayed in the funnel as `too_easy`.
- The 6 MB cached TLA prefix contained 10,397 complete rows and 921 mythic
  games. The pass 4 funnel was 109 lethal turns, 35 reconstructed, 12
  replay consistent, and 11 verified. There were 74 same-turn concessions
  and one truncated gzip tail. The archive SHA-256 is
  `d16da3d025ac0676afba4b49b61a62fbd96dd0046ab967c395b235ad75c458fc`.
- The replay archive zero-fills the unplayed opponent half of the last
  round. Arena ability IDs resolve through `abilities.csv`. Triggers and
  mana taps differ from deliberate activations. Self-reference
  normalization recovered 10 of the 13 previously unmapped turns in a
  direct check, including Clue and Fire Nation Cadets.
- The rules-type animation check blocked 48 candidates, including the two
  earlier corrupted boards `tla_b94f3d2f1f65a170_t9` and
  `tla_a5ce3d085b4505bf_t7`. The previous Earthbending Lesson verdict was
  withdrawn. All 11 pass 4 files were validated and nine passed, including
  the second Lightning Strike target at move 4 and Sold Out's target at
  move 2. See [the report](../experiments/reports/pro_game_ingest.md).
- The two cached mixed runs read 95 mythic ladder games and 17 games in
  four pro feature matches. They kept 12 candidate records and emitted
  one verified ladder position. No written coverage position verified.
  The final prompt used four Claude Haiku 5.5 calls at an estimated
  USD 0.00743443 when first cached. The cached reruns reused the replies.
- Survey evidence is in `.runs/mtg539-survey.RkdqgI/{metrics.json,measure.py}`.
  The report preserves the FDN, Forge, modern Standard, and archived
  decklist overlap measurements. A name match leaves live state unknown.
- Cached output trees, per-file checksums, timings, and suite verdicts
  are in `.runs/mtg539-controls.liagLq/`.

## Survey baseline (fetched 2026-11-30)

| Source | Access and state | Reach |
|---|---|---|
| 17Lands replay CSV | Range requests work. Both boards and life at each turn-end. One known hand, no exact taps, targets, block pairs, counters or attachments. | 105 files in 28 sets. TLA PremierDraft approximately 330 MB. |
| WotC Wayback written coverage | Pages are intermittent. Narration offers partial choices and life, usually no full board. | Hundreds of events. Match-report total is unmeasured. |
| YouTube with official decklists | Captions available but garble card names. Keyframe reading is untested. | Hundreds of matches. |
| magic.gg, Melee, MTGTop8 | Decklists are available and supply deck constraints. | Thousands of lists. |
| Pro MTGO and Arena logs | No public corpus located. | Unknown. |
| 17Lands replay JSON | Shared links reach single games. No bulk index. | Unknown. |
| Community articles, Discord and X | Possibility Storm was image-only in the probe. SCG, CFB and TCGplayer access or completeness varied. | Unknown. |
| Forge puzzles | GPL files expose authored boards. Survey only. | 379 in the probe. |

17Lands is the scalable primary source of strong ladder games. Written
coverage contributes actual pro matches. Compare them by retained state
and yield, and constrain scale estimates to the measured source and format.
Defer video analysis, missing card implementation, engine injection changes,
non-lethal families and actually running 5,000 games.
