# Real games to verified tactical positions

The prototype verified **eight positions from 921 mythic 17Lands games**
in a cached Avatar Premier Draft sample. Three positions test spell targets
and five test a trailing attacker toggle. Two of the three target tests
offer only self-targeting traps. All eight held against all legal defenses
from the tested decision on deal 0. Written Pro Tour coverage
yielded six sourced fragments from 17 reported games and zero verifiable
positions in the earlier mixed run.
The prototype provides a repeatable way to collect and screen strong ladder
positions. Pro matches need more complete source state and action records.

## Source ranking

The November 30, 2026 survey ranked sources by accessible state and work per
usable game. Catalog overlap counts distinct verbatim card or token names
matched against 1,146 native card names and 46 token display names. A name
match alone gives no evidence about which token variant, attachment, or
effect was in play.

| Rank and source | Accessible evidence and reach | Coverage and cost |
| --- | --- | --- |
| 1. 17Lands public replay CSV | Both boards and life at turn end, one known hand, and turn-level action lists. The survey found 105 replay archives across 28 sets. TLA Premier Draft was about 330 MB. | 282/282 names in the 109 TLA candidates. FDN had 294/299 in a 300,001-byte prefix of 518 complete rows across all ranks. Deterministic extraction and local CPU verification with no model calls. [17Lands public datasets](https://www.17lands.com/public_datasets) |
| 2. Wizards written feature coverage | Four archived matches supplied 17 reported games. Prose records selected actions and sometimes life totals. Archive availability varies. | 12/42 names across six sourced fragments, including registered main decks where available. Four model calls cost an estimated USD 0.00743443. Zero verified positions. |
| 3. Digital VOD with commentary, selective keyframes, and official decklists | Broadcasts give visible board and life evidence, with hidden state and off-camera actions still uncertain. The survey found captions that garbled names. Keyframe accuracy, annotation time, and yield remain unmeasured. | Arena Championship 13 had 92/395 names across 89 lists on the A–K page, including sideboards. Decklists constrain names and counts. [Arena Championship 13 A–K decklists](https://magic.gg/decklists/arena-championship-13-standard-decklists-a-k) |
| 4. Player-supplied Arena or MTGO logs and shared replays | The survey found individual 17Lands replay links and no public bulk action-log corpus for pro events. A permitted log could supply more precise play-by-play. | Acquisition cost, state completeness, and catalog overlap are unmeasured. |
| 5. Community articles, Discord, and X | Access and completeness varied. The Possibility Storm probe exposed images. Individual records may warrant manual reconstruction. | Volume, extraction accuracy, and cost per usable position are unmeasured. |

The written sample used the Kyoto 2009 final, Honolulu 2006 semifinal,
Dragons of Tarkir 2015 final, and Chicago 2000 quarterfinal. Chicago's
Top 8 decklist archive probe returned a Wayback 404. The Kyoto and Honolulu
Top 8 decklists covered 9/104 and 12/119 names, or 16/215 across their union.
The two Dragons of Tarkir finalist lists embedded in the report covered
14/54. The three snapshots together covered 24/262 distinct names across
18 lists, including sideboards.
[Kyoto](https://web.archive.org/web/20150430064427id_/http://magic.wizards.com/en/events/coverage/ptkyo09/finals-controlling-giant)
· [Honolulu](https://web.archive.org/web/20171029090327id_/https://magic.wizards.com/en/articles/archive/event-coverage/semifinals-warning-flammable-owls-2006-03-05)
· [Dragons of Tarkir](https://web.archive.org/web/20150416004026id_/http://magic.wizards.com/en/events/coverage/ptdtk/finals-martin-dang-red-aggro-vs-shota-yasooka-black-blue-control-2015-04-12)
· [Chicago](https://web.archive.org/web/20171031195946id_/https://magic.wizards.com/en/articles/archive/event-coverage/quarterfinal-feature-match-zvi-mowshowitz-usa-vs-brian-kibler-usa)

Forge offers authored boards for comparison. At the surveyed revision, 32
evenly spaced puzzles out of 379 indexed covered 40/415 names in saved zones,
excluding Forge token keys and precast scripts.
[Forge puzzle directory at the surveyed revision](https://github.com/Card-Forge/forge/tree/c526d43f19ff1e337deec61cd2f2fdf31ceb8159/forge-gui/res/puzzle)

## State and proof

| Sample | Games | Candidate records | Reconstructed | Replay consistent | Verified | Forced on ingestion deal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TLA, 6,000,000-byte prefix | 921 | 109 | 34 | 12 | 8 | 8 |
| Previous search, same prefix | 921 | 109 | 34 | 12 | 8 | 8 |
| Earlier TLA, same prefix | 921 | 109 | 35 | 12 | 11 | 10 |
| Earlier TLA, mixed run prefix | 95 | 5 | 1 | 1 | 1 | 1 |
| Earlier written coverage, mixed run | 17 | 7 | 0 | 0 | 0 | 0 |

The large prefix contained 10,397 complete archive rows before the rank
filter. Another 74 same-turn finishes had positive opponent life and were
counted as concessions. The partial gzip tail was skipped. Both entry life
totals and the known player's hand were available for all 109 candidates.
The previous opponent turn supplies the boards. Adding the first recorded
draw gives the hero's main-phase hand. The opponent's hand size comes from
the archive, and basic lands fill that hand for verification. Previously seen
copies give a partial opponent list. Exact taps, targets, block pairs, and
attachment hosts are absent. Reconstruction infers taps from the preceding
attack and spent mana. Native search finds a legal ordering, payments, and
targets using the recorded hero lands, spells, activations, and attackers.
The search tries opposing targets, descending positive X, and general
payment before manual taps. On the Crashing Wave turn, this general order
exhausted 50,000 search nodes before reaching a lethal line. For variable
creature target counts, the ingester tries the recorded land play first
and starts X near the number of untapped defenders absent from the
recorded blocks. The search collects up to 12 distinct completions and
spends at most 512 more nodes after the first win. Proof tries them in
recorded blocker agreement order, with final life breaking ties. Damage
remains source evidence alongside the line.

The mixed command read 1,121 complete TLA archive rows from its 650,000-byte
prefix and six cached coverage documents. It emitted 12 rows, including one
invalid extraction whose 17-word Kyoto excerpt exceeded the 16-word cap.
None of the six remaining coverage rows had both entry life totals. Three
had both registered main decks. In the Chicago spot check, the cited attack
preceded an unspecified finish. A matching excerpt establishes attribution,
and this case shows why it cannot establish the claimed lethal line. The
mixed run's source turn also appears in the 6 MB result.

For each retained line, the ingester first tries the whole turn, then checks
eligible hero decisions in ascending order before blockers. It records where
the test starts, the traps from that point, and the full reconstructed
winning line. Controls, the draw probe, additional deals, and the response
check share 50,000 proof nodes per turn. A reachable draw or a probe timeout
requires seven more deals. The random screen uses the proved deals.

The all-response check follows the reference until a different opponent
reply, then searches for a legal winning continuation. Different
multi-blocks can open a combat damage assignment prompt. A refuting defense
rules out that completion. The analysis runs on deal 0 only, the first
reconstructed deal. Its hidden hand contains basic lands. An exhausted
response search stays visible as `incomplete`.

All eight reference replays reproduced the recorded blocker multiset. Six
also reproduced the final life exactly. The second Lightning Strike example
and the Crashing Wave example both ended at −1 life in the engine. The
archive records −2 for both. The eight position files match the previous run
after removing the source format field.

- Crashing Wave now announces X=2 and taps Cruel Administrator and Azula,
  On the Hunt before the tested Uncle Iroh attack. The earlier X=0
  completion was refuted. The X=2 completion held in one terminal branch.
- Razor Rings now targets the opponent's Dragonfly Swarm. The tested
  attack with Jeong Jeong's Deserters held across 30 terminal branches.
- The War Balloon activation on `tla_8595d07be3822ce4_t7` now produces the
  blocking `opponent_ability` gap. Six turns carried that gap, five
  alongside an earlier reconstruction blocker.
- Both 10/32 random-solve lines stayed in the funnel as `too_easy`.
  `tla_addf8b510e1ac5f0_t6` remained replay-consistent and was refuted after
  630 terminal branches. One more replay reached the proof limit.
- The separated draw budget kept the Ally attack on
  `tla_fe825bf413d3f152_t9` at cut 7. The previous run reached only
  Earth Kingdom Jailer at cut 8.

### Suite validation

All eight emitted files passed `ingest verify` with exit status 0 and a
`forced` response check. The cut is the zero-based hero move in the full
reconstructed line. Offline random counts use the validated deal seeds.

| Position | Tested choice and cut | All responses | Suite random solves | Proof deals | Suite verdict |
| --- | --- | --- | ---: | ---: | --- |
| `tla_0fd353e6197f1788_t6` | Target the opponent with the second Lightning Strike, 4 | Forced | 0/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_4ff5667293092119_t6` | Attack with Uncle Iroh, 12 | Forced | 3/32 | 1 | Accept, `search_solvable` |
| `tla_61bf358b656e4ff5_t7` | Attack with Vengeful Villagers, 6 | Forced | 0/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_9e1b14d4da8ec7a1_t10` | Attack with Jeong Jeong's Deserters, 14 | Forced | 3/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_a1d7587bc439f21e_t6` | Target the opponent with Lightning Strike, 6 | Forced | 0/32 | 8 | Accept, `search_solvable` |
| `tla_c85210e95c82a7b6_t6` | Target Master Piandao with Sold Out, 2 | Forced | 5/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_e8edb245bc9b9e4f_t6` | Attack with Aang, the Last Airbender, 9 | Forced | 3/32 | 8 | Accept, `search_solvable` |
| `tla_fe825bf413d3f152_t9` | Attack with Ally, 7 | Forced | 0/32 | 1 | Accept, `search_solvable` |

The source rows retain `turn.limited_set`. Offline verification takes
`--set` for deck checks and hidden-deck sampling and defaults to TLA. In a
synthetic Foundations smoke test, ingestion emitted a position with Burst
Lightning. `ingest verify --set FDN` accepted it. The TLA suite rejected
the same deck.

## Highest-leverage gaps

- Animated permanents blocked 48 TLA candidates, up from 31 under the
  original land-zone intersection check. The leading names were Forest
  (21 candidates) and Invasion Submersible (14). The archive's creature
  zone can flag the missing state even when the same card is absent from
  its printed zone. The actual animation effect, counters, and often the
  object's provenance need to come from a more detailed record.
- Ambiguous tokens blocked 15 candidates, including eight each for Soldier
  and Spirit. Attachment ambiguity blocked 13, including eight for Path to
  Redemption. Transformed faces were present in eight candidates, and
  excess battlefield copies indicated a token copy in three. Retain token
  variants and distinguish transformed faces, copies, and attachment
  hosts by object identity. The native state editor can bind an attachment
  target when moving a card onto the battlefield.
- Canonicalizing self-references made the activation text match on 10 of the
  13 formerly unmapped turns in a separate check, including Clue and Fire
  Nation Cadets. Two turns reached activation matching and still failed it.
  Of the 34 reconstructed turns, 14 had no winning completion within the
  source constraints and eight reached the 50,000-node completion limit.
  Exact action order, targets, and block assignments would better constrain
  the search.
- TLA needs richer state before more card definitions. FDN is the next
  high-overlap sample. Its five unmatched names were Condemn, Embercleave,
  Fiend Artisan, Grim Tutor, and Temporal Manipulation. Measure their impact
  on candidate rejection before prioritizing them. Historical and recent
  Standard measurements favor choosing a well-covered match before committing
  to implementing cards. The three Dragons of Tarkir fragments shared 29
  missing names from the finalist decks and reported plays. Even full card
  support would leave every observed coverage entry snapshot incomplete.
- Extend the shared position builder for facts a source can supply. The
  current root is turn-one precombat priority. Direct phase, turn, stack, mana
  pool, graveyard-source, and library-order setup become useful after obtaining
  exact boundary facts and a line that depends on them. The measured TLA gaps
  put animation, token variants, and attachments first.

## Scaling the same TLA workload

The cached 6 MB run took 97.28 seconds of wall time and 88.29 seconds of
user CPU time on the shared host, about 12 wall seconds or 11 user CPU
seconds per verified position. Offline verification added 69.65 wall
seconds and 65.73 user CPU seconds. The previous eight-position run took
368.72 wall seconds and 197.13 user CPU seconds. The second Lightning
Strike turn previously exhausted its 50,000-node completion budget after
verifying the first line. Bounded collection now checks a small set of
completions before proof. The two 11-position runs before the defense and
difficulty gates took 257.32 and 485.28 wall seconds and 174.55 and 187.62
user CPU seconds. The earlier cached mixed runs took 13.77 and 12.34 wall
seconds.

A preliminary implementation tried the land play first on every turn. The
Lightning Strike position `tla_a1d7587bc439f21e_t6` changed its prelude order,
and Flat MC reached roughly 14 GB RSS in a coupled mana-payment search
during a random playout. That check was stopped after nearly ten minutes.
Limiting land-first ordering to spells with variable creature target counts
recovered the earlier Lightning Strike prelude and win. Its offline check
accepted all eight proof deals in 110.41 wall seconds.

The earlier coverage run took 63.85 seconds with the HTML already cached
and four fresh Claude Haiku 5.5 calls. The calls used 24,346 input tokens
including cache reads and writes and 8,709 output tokens. The separate
prompt probe cost an estimated USD 0.00721140. Coverage cost per verified
position is undefined at zero yield.

The following estimates scale the latest ingestion time and yield from
the 921-game prefix. Byte sizes use decimal MB. Host contention affects
wall time. Ordering, difficulty, and deduplication could change yields
farther into the archive. Written coverage and other sets need their own
measurements.

| Mythic TLA games | Compressed prefix | Cached wall time | User CPU time | Candidate turns | Verified |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.65 MB | 11 s | 10 s | ~12 | ~1 |
| 1,000 | 6.5 MB | 1.8 min | 1.6 min | ~118 | ~9 |
| 5,000 | 32.6 MB | 8.8 min | 8.0 min | ~592 | ~43 |

For 100 games, run one bounded replay prefix and inspect the full funnel,
including the recorded evidence for rejected turns. For 1,000, extend the
prefix, fingerprint the archive and lookup tables, and deduplicate by source
row hash before running the same controls. Run `ingest verify` on the emitted
positions to check their offline verdicts. For 5,000, stream complete rows from
the cached gzip once. Partition extracted turns into bounded worker batches,
reuse the catalog in each worker, and merge results in source order.
Checkpoint completed batches against the input digests and proof settings so
a retry reuses their evidence. That worker and resume design is a scale-up
proposal. The prototype publishes each run atomically to a fresh directory.

At the observed rate, 100 verified ladder positions would need about 11,500
mythic games before deduplication. A corpus of verified pro matches needs
better source records. A bounded digital VOD pilot can pair official decklists
with frames at turn entry and the decisive choice, then compare its manually
checked action order and completeness with the structured baseline.

## Reproduction

The defense and difficulty gates were introduced in `07d6c783d` and
`37fd87d5e`. Bounded collection and the shared proof budget are in
`1655e6231`. Both eight-position runs used Python 3.13.15 on arm64 macOS.
The latest managym extension SHA-256 was
`ebe112d45c64e82bed93b3109e7dd8fb454d794485274c3b1a727d539d819faf`.
The previous run used
`8e9e8a1e815bcec26f4461503593a51d0f1719b993570d893756cb3a7b7776a3`.
Use the November 30 cache with the retrieval-date sidecars, the
`cards.csv` and `abilities.csv` lookup tables, and the coverage HTML and
replies. The cached 6 MB archive SHA-256 is
`d16da3d025ac0676afba4b49b61a62fbd96dd0046ab967c395b235ad75c458fc`.
The source survey script and metrics are in `.runs/mtg539-survey.RkdqgI/`.
The latest funnel, replay audit, and per-file verification logs are in
`.runs/mtg539-ranked.GtvZ7G/`. The previous eight-position run is in
`.runs/mtg539-faithful.AEZRGY/`.

| Latest TLA output | SHA-256 |
| --- | --- |
| Checksum list | `f2a14e682555ab8d504cfd475733f47823cd75d6a2d0b517af6e49da8e761f92` |
| `candidates.jsonl` | `a96cf3f467ffc324b0cf94c2281bd61e1d72adf75ce9b63cf253d5cc2859f11e` |
| `gaps.json` | `8c6aed766fa477c06999444666f868b4c51c3939d0d29d39fb55a713303eb637` |

```sh
mkdir -p .runs
run_dir=$(mktemp -d .runs/mtg539-ranked.XXXXXX)
uv run python -m manabot.tactics.ingest run \
  --source 17lands --set TLA --rank mythic --max-bytes 6000000 \
  --out "$run_dir/tla"
for file in "$run_dir"/tla/positions/*.json; do
  uv run python -m manabot.tactics.ingest verify --set TLA "$file"
done
```

### Earlier cache repeatability

At `6f47603d3`, both pairs of cached output trees matched byte for byte.
The trees, timers, checksums, CLI probe, and full suite verdicts are in
`.runs/mtg539-controls.liagLq/`. The mixed run's one position matched
the same position in the 6 MB output at that revision.

```sh
mkdir -p .runs
run_dir=$(mktemp -d .runs/mtg539-controls.XXXXXX)
for pass in a b; do
  uv run python -m manabot.tactics.ingest run \
    --source 17lands --set TLA --rank mythic --max-bytes 6000000 \
    --out "$run_dir/tla-$pass"
  uv run python -m manabot.tactics.ingest run \
    --source mixed --set TLA --rank mythic --max-bytes 650000 \
    --out "$run_dir/mixed-$pass"
done
for sample in tla mixed; do
  diff -qr "$run_dir/$sample-a" "$run_dir/$sample-b"
  for pass in a b; do
    (cd "$run_dir/$sample-$pass" && shasum -a 256 candidates.jsonl gaps.json positions/*.json) \
      > "$run_dir/$sample-$pass.sha256"
  done
  cmp "$run_dir/$sample-a.sha256" "$run_dir/$sample-b.sha256"
  shasum -a 256 "$run_dir/$sample-a.sha256"
done
uv run python -m manabot.tactics validate "$run_dir"/tla-a/positions/*.json
```

| Output | TLA SHA-256 | Mixed SHA-256 |
| --- | --- | --- |
| Checksum list | `aa892fc26442e16f7111bb92f7241e79dadb64e339726404b519bc381e151477` | `5e616b268b08cecd9f07d7e1bf5770cbd502a57c7aebb3cda0eef4d3565927fe` |
| `candidates.jsonl` | `bdf71ec3c303e63df5978f365659f1cc6f89395472948e44bd1da0ebd9563427` | `48813c780027072f3583afa15da89277fd4c4b7b2583daf46a225dc3fd0b8591` |
| `gaps.json` | `1b2666aef4ca18d429131d32cbb0d7d68d70c4498dcfce7af1ae9c6e299f9c2a` | `8898d99ce13b14fe82e5c8966a9a508caa42ec88d3d3137a06e4035f01780824` |

[CLI documentation](../../docs/evaluation.md#tactics-ingestion)
