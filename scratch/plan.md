# MTG-539 — Real games to verified tactical positions

## Outcome

One command turns high-level games into candidate lethal positions and
reports where reconstruction or proof fails.

```sh
uv run python -m manabot.tactics.ingest run --source 17lands --set TLA \
  --rank mythic --max-bytes 6000000 --out .runs/tactics-ingest
uv run python -m manabot.tactics.ingest verify \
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
6. **Next: separate search from proof, one format owner, orthogonal draw
   probe** (concept review of `a900750e6`, `scratch/concept-review.html`).
   One pass, then rerun the cached 6 MB TLA funnel and `ingest verify` on
   every output:
   - **f1 search vs proof** (`turn_search.py`, `verification.py`,
     `reconstruct.py`): `verify_turn()` collects distinct completions
     (deduplicated by their choice sequence) in one bounded search, ranks
     them by (blockers match, life match), and verifies in that order,
     stopping at the first verified line once no better-agreeing candidate
     remains. Count each `response_check()` against the turn's budget. Today
     `tla_0fd353e6197f1788_t6` verifies on leaf 1 and then spends all 50,000
     nodes on 606 skipped leaves, so the funnel takes 369 s rather than 257 s.
     Replace the `variable_creature_targets` (`spec == "Creature" and max_x`)
     check with general offer ordering: opponent targets first and
     positive X descending. Keep land-first ordering off while the f4 OOM is
     live. If general ordering loses Crashing Wave X=2 on
     `tla_4ff5667293092119_t6`, keep the narrow rule and record that.
   - **f2 format** (review Q1, headless pick **1a**; alternative 1b, a
     validated format field on `Position` read by suite `validate`, was
     passed over because the suite admits TLA Limited only and a field
     changes `position_digest()` for authored files): remove
     `Position.limited_set`. `ExtractedTurn`/`candidates.jsonl` keep the
     set; `ingest verify` takes `--set` (default `tla`). An unknown set code
     is a CLI or source error and must not become `Gap(kind="injection")`.
     This is irreversible once files are published, so the pick needs review.
   - **f3 proof primitives** (`proof.py`, `validation.py`): split the draw
     probe out of `prove()` as its own primitive with its own node count;
     restore `prove_deals()` to suite-only code (no `first`/`remaining_nodes`).
     Ingest's budgeted multi-deal loop lives in `ingest/verification.py`,
     counts exact spent nodes, and needs no `replace(proof, failures=())`
     or second `score_random()`.
   - Docs: state in `ingest verify` output, `docs/evaluation.md`, and the
     report that the all-responses check covers deal 0 only (review Q3,
     headless pick **3a**, alternative 3b, which checks every proved deal).
     Describe what the outputs test: two of three spell-target outputs
     have only self-targeting traps, and five of eight test a trailing
     attacker toggle (Q2, pick **2a**, no trap-quality filter here).
   - Teaches: whether bounded, deduplicated search keeps the eight
     verified outputs at lower wall time without card-specific ordering.

## Deferred findings

- **Flat MC coupled mana payment OOM** (review f4), a separate engine
  Task: when Plains was played before Jet's Brainwashing on
  `tla_a1d7587bc439f21e_t6`, `ingest verify` Flat MC entered native
  coupled payment search (`managym/src/flow/mana*`) and grew to about
  14 GB RSS in 10 minutes. Repro: reverse `37fd87d5e`'s land-order
  restriction and run `ingest verify` on that file. This needs a Rust fix,
  which falls outside this Task.

- **Review f4 extras** for the same cleanup PR below: `back_faces` keys
  on an English reason string (`reconstruct.py:55`); `hero_cards_outside_deck`
  drops the card name; `choices.py:92-96` matches discard on
  `DISCARD + SELECT_CARD` while `turn_search.py` maps every `SELECT_CARD`
  to `select` (live drift).
- **Hero locked to reference until villain deviates** in
  `all_villain_responses()`; a full hero AND-OR search would take a
  larger node budget. Diagnostic only.

- **Choice/action and Position shell cleanup** (review f6), one small PR
  after MTG-535 and MTG-539 land: move `choice_for_offer` beside
  `resolve_choice` in `choices.py` (removing `turn_search.py`'s reverse
  table), let `play.py` build from a root board spec so `reconstruct()`
  drops its placeholder `Position(win=(Pass(),), traps=((Pass(),),))`,
  remove the redundant tapped-token `set_tapped` in `play.py:118`, and let
  `reconstruct()` emit `missing_entry_snapshot` for coverage rows instead
  of `coverage.py:367` stamping it unconditionally.

## Evidence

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
