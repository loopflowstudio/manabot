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
2. Written coverage and survey measurements. Fetch Pro Tour reports and Top 8
   decklists from Wayback, extract prose fields into the same turn record, and
   emit candidates and gaps through the existing output path. Add the cache
   fixture and run a real sample across the two sources. Measure overlap for
   FDN replay data, Forge puzzles, magic.gg decklists and the archived Top 8s
   for the survey.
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

## Pass 2 entry points

- `manabot/tactics/ingest/turn.py` defines the shared records and
  `manabot/tactics/ingest/__main__.py` owns the CLI and output funnel.
  The coverage source should return `ExtractedTurn` through that same path.
  Compute missing cards, mechanics, and snapshot gaps in Python. A prose
  excerpt can anchor a turn without supplying the state required for proof.
- Use `claude -p --model haiku --output-format json`. Save the actual model
  id and token usage. Cache the source bytes and raw reply outside `--out`.
  Key replies by source digest, prompt digest, and model. Keep invalid
  extraction evidence with `extractor_invalid`. Skip and count Wayback's
  temporarily-offline documents and pace its requests at least two seconds
  apart. Public source text passes through the tools as data.
- The four seed matches are Kyoto 2009 final, Honolulu 2006 semifinal, Dragons
  of Tarkir 2015 final, and Chicago 2000 quarterfinal. The fetched research
  files are under `/tmp/mtgsrc.txoXDp` on this machine. Start with
  `c_kyo09.json`, `kyo_f.html.txt`, `kyo_d.html.txt`, `hon_sf.html.txt`,
  `hon_d.html.txt`, `chi_q.html.txt`, `pd.json`, and `forge_pz.json`.
  Use a smaller `--max-bytes` for the 10–25-turn mixed-source demonstration.
  The 6 MB run supplies the broader yield and proof point evidence.
- The four full source and output checks are a mixed batch, five deterministic
  all-response positions with refuted traps, suite verdicts if available,
  and a report with observed rates. Check `docs/evaluation.md#tactics-ingestion`
  against the CLI. Coverage and the report are marked as pending there.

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
