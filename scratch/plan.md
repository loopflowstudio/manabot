# MTG-539 — Real games to verified tactical positions

## Outcome

One command turns high-level games into candidate lethal positions and
reports where reconstruction or proof fails.

```sh
uv run python -m manabot.tactics.ingest run --source 17lands --set TLA \
  --rank mythic --max-bytes 6000000 --out .runs/tactics-ingest
uv run python -m manabot.tactics.ingest verify \
  .runs/tactics-ingest/positions/tla_fe825bf413d3f152_t9.json
```

The ingester writes `candidates.jsonl`, `gaps.json`, and `positions/<name>.json`.
Keep the source facts and missing information in `ExtractedTurn` and engine
evidence in `Verification`. The shared MTG-535 `Position` and `prove` own
controls. Training, Rust rules, and suite admission are outside this change.

## Passes

1. 17Lands lethal turns to verified positions — `4df6f11cf`.
2. Cached Pro Tour coverage, mixed-source run and catalog survey — `bb89d8f90`.
3. Evidence and report. Publish `experiments/reports/pro_game_ingest.md` with
   source rankings, state completeness, measured catalog overlap, cost per
   position, reachable volume, failure modes, highest-leverage gaps and the
   design for 100, 1,000 and 5,000 games. Check two fresh output directories
   for identical digests using cached sources, and retain results of the
   separate suite-admission checks.

## Pass 1 evidence

- The 6 MB TLA PremierDraft prefix contained 10,397 complete rows and 921
  mythic games. The funnel was 109 lethal turns, 38 reconstructed, 14 replay
  consistent, and 10 verified. There were 74 same-turn concessions and one
  truncated gzip tail. All 282 distinct observed names were catalog or token
  names. The run took 201 s elapsed with the source already cached.
- On the first full-turn proof probe, 13 of the 14 replay-consistent turns
  exhausted the 10,000-node proof budget and one passed. A legal prelude
  reached the tested choice before blockers and brought the final yield to
  ten with a 2,500-node budget per proof. Eight fixed reference lines held
  under every legal villain continuation from the tested decision. Two
  offline verification passes over all ten had identical stdout SHA-256
  `a3fae692e968a4c29b214ce3fb2a922e3f46e6ce8e507eedb0a8f60afa4ee7cd`.
- Full evidence is in `.runs/mtg539-cuts.hj1yJG/results/`. The replay archive
  prefix in `.runs/tactics-ingest-cache/` has SHA-256
  `d16da3d025ac0676afba4b49b61a62fbd96dd0046ab967c395b235ad75c458fc`.
  It can be read without network access. The real waterbend fixture and
  authored control test native replay and deterministic persisted output.
- The replay archive zero-fills the unplayed opponent half of the last round.
  Treating the populated zero fields as a played turn rejected valid games.
  Read the preceding opponent turn according to play/draw. Arena ability IDs
  resolve through the official `abilities.csv`. Triggers and mana taps differ
  from deliberate activations. Ability matching currently uses printed rules
  text and a source name. Keep unmappable activations as gaps.
- Leading blocking gaps include animated Forest (20 candidates), Path to
  Redemption attachment (8), ambiguous Soldier and Spirit tokens (8 each),
  opponent cast from a hidden zone (5), and animated Island (5). Their
  candidate counts overlap. Seven reconstructed searches exhausted the
  50,000-node completion budget. Four replay-consistent turns exhausted
  full-turn proof without a proved later decision.
- Ingestion verification and suite admission remain separate. Eight
  all-response successes include easier positions that the suite can reject.
  The four emitted positions with random rates at or below 0.20 all passed
  suite `validate`. Two of those also held against every legal response.
  Verdicts are in `.runs/mtg539-final-admission.aVETlm`.
  The earlier full-turn Earthbending Lesson proof
  (`tla_b94f3d2f1f65a170_t9` in `.runs/mtg539-proof.JWFk90/results/`)
  passed suite `validate` with random rate 2/32. The focused variant selected
  by the lower proof budget is easier. The earlier proof is a fifth distinct
  position that passed suite validation. Preserve the variant and diagnostic
  distinctions in the report.
- The shared verifier uses the native heuristic opponent. A synthetic villain
  script refuting an ablation is deferred. Such a script must also bind
  legally across the win and exhaustive trap/cook continuations, which may
  offer different blockers and attackers. Existing authored admissions still
  bind their original digests after token support.

## Pass 2 evidence

- Run `--source mixed --set TLA --rank mythic --max-bytes 650000` for the small
  demonstration. `.runs/mtg539-mixed.g1JZW1/results/` and the fresh cached
  `.runs/mtg539-mixed.QsyUNN/results/` matched byte for byte. The first run,
  with the source documents cached from a preliminary probe and four fresh
  Claude calls, took 63.85 s. Both runs read 95 mythic TLA games
  from 1,121 complete archive rows and 17 reported games from four Pro Tour
  matches. They retained 12 records (five TLA, six partial prose, one
  invalid extraction). Three reconstructed and two verified. Both verified
  TLA positions held under all legal villain responses at the tested
  decision. TLA candidates had both entry life totals in 5/5 and covered
  93/93 distinct names. Prose had both entry life totals in 0/6, both
  registered main decks in 3/6, and covered 12/42 distinct names. A 17-word
  Kyoto excerpt exceeded the 16-word limit and the full reply is retained.
- The final coverage prompt used `claude-haiku-5-5` four times across the
  six downloaded documents. Usage was 24,346 input tokens including cache
  reads and writes and 8,709 output tokens. The four CLI estimated costs
  totalled USD 0.00743443. The preliminary prompt probe totalled another
  USD 0.00721140. No coverage result verified. A spot check found a Chicago
  candidate where the cited attack preceded a later, unspecified finish.
  Treat excerpt validation as a source check and count the evidence gap
  separately from catalog overlap. Chicago's advertised Top 8 archive URL
  returned a Wayback 404, so the seed match uses the report alone.
- The cached mixed candidate and gap SHA-256s are
  `9d135389952fc735310946f8ada635cbe174b457e7e28a827604f9581509b06f`
  and `9d2312af6a51b4b95b9faee5f459cc364dc8ea9591e65b78e11ddfeb792767da`.
  The two positions are already in the broader 6 MB TLA result.
- Survey evidence and its measurement script are in
  `.runs/mtg539-survey.RkdqgI/{metrics.json,measure.py}`. Distinct verbatim
  names were compared with 1,146 native card names and 46 token display
  names. FDN PremierDraft had 294/299 in a 300,001-byte prefix (518 complete
  games of all ranks). Forge had 40/415 across 32 evenly spaced puzzles
  from 379 indexed at `c526d43f19ff1e337deec61cd2f2fdf31ceb8159`. Forge
  counts named cards in the saved zones and omits Forge token keys and
  precast scripts. The magic.gg Arena Championship 13 A–K page had 92/395
  across 89 decks including sideboards. The two Top 8 pages had 16/215 in
  the union of 16 decklists including sideboards (Kyoto 9/104 and Honolulu
  12/119). The two Dragons of Tarkir finalist decks embedded in the match
  report added the separate measurement 14/54. All three snapshots together
  had 24/262. These are samples of availability, and a name hit does not
  establish the rules state needed to replay its card.
- The cached coverage CLI, pacing, public replay and deterministic controls
  passed four focused tests. Pass 3 should write
  `experiments/reports/pro_game_ingest.md`, check the 6 MB funnel in two
  fresh output directories with cached sources, and carry the all-response
  and suite-admission evidence from pass 1 into the report.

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
