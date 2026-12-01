# Real games to verified tactical positions

The prototype verified **eight positions from 921 mythic 17Lands games**
in a cached Avatar Premier Draft sample. Three positions test spell targets
and five test a trailing attacker toggle. Two of the three target tests
offer only self-targeting traps. Every proved deal covers all legal defenses
from the tested decision. Written Pro Tour coverage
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

| Sample | Games | Candidate records | Reconstructed | Replay consistent | Verified |
| --- | ---: | ---: | ---: | ---: | ---: |
| TLA, 6,000,000-byte prefix | 921 | 109 | 34 | 12 | 8 |
| Passes 5–8, same prefix | 921 | 109 | 34 | 12 | 8 |
| Earlier TLA, same prefix | 921 | 109 | 35 | 12 | 11 |
| Earlier TLA, mixed run prefix | 95 | 5 | 1 | 1 | 1 |
| Earlier written coverage, mixed run | 17 | 7 | 0 | 0 | 0 |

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
The search tries opposing targets, descending positive X, and automatic
payment before manual taps. When an automatic payment leads to a recorded
win, the search skips manual taps at that prompt. The general target
ordering exhausted 50,000 search nodes on the Crashing Wave turn before
reaching a lethal line. For variable creature target counts, the ingester
tries the recorded land play first
and starts X near the number of untapped defenders absent from the
recorded blocks. The search collects up to 12 completions and spends at
most 512 more nodes after the first win. Payments and same-step priority
passes share one slot per timed choice sequence. The first legal realization
of each sequence goes to proof, which tries recorded blocker agreement first
and uses final life to break ties. The Crashing Wave ordering still matters
because deduplication starts after the search reaches a win. Damage remains
source evidence alongside the line.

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
winning line. The shared proof follows that reference once and searches
each alternate opponent reply for a winning continuation. A refuting defense
ends verification of that completion before a later cut can move past it.
The first proof and any confirmation deals share 50,000 proof nodes per
turn. If the first proof touches a library during the prelude, reference,
or a searched branch, the same controls must hold on seven more deals.
Offline validation stops on a control proof timeout. The random and
heuristic screens use the proved deals.

All eight reference replays reproduced the recorded blocker multiset. Six
also reproduced the final life exactly. The second Lightning Strike example
and the Crashing Wave example both ended at −1 life in the engine. The
archive records −2 for both. All eight position files match pass 8 byte for
byte. The win-only schema records choices for both players, including the
blocks in the Ally, Aang, and Jeong Jeong's Deserters lines.

- Crashing Wave announces X=2 and taps Cruel Administrator and Azula,
  On the Hunt before the tested Uncle Iroh attack. The earlier X=0
  completion was refuted.
- Razor Rings now targets the opponent's Dragonfly Swarm. The tested
  attack with Jeong Jeong's Deserters survived every legal reply.
- The War Balloon activation on `tla_8595d07be3822ce4_t7` now produces the
  blocking `opponent_ability` gap. Six turns carried that gap, five
  alongside an earlier reconstruction blocker.
- Both 10/32 random-solve lines stayed in the funnel as `too_easy`.
  `tla_addf8b510e1ac5f0_t6` stayed replay-consistent. Its first proof
  found a refuting defense at cut 0 after 1,163 nodes and recorded
  `win_failed`. Pass 7 reported `adversary_incomplete`.
- The Ally attack on `tla_fe825bf413d3f152_t9` remains at cut 7.
  The earlier budget reached only Earth Kingdom Jailer at cut 8.

### Suite validation

Seven emitted files passed `ingest verify --set TLA` with exit status 0 in
pass 9. The Ally position passed the proof and random screen. Its offline
Flat MC check was stopped during native mana-payment search. The cut indexes
the tested hero choice from zero in the full reconstructed line for both
seats. Random counts use the proved deal seeds.

| Position | Tested choice and cut | Suite random solves | Proof deals | Suite verdict |
| --- | --- | ---: | ---: | --- |
| `tla_0fd353e6197f1788_t6` | Target the opponent with the second Lightning Strike, 4 | 0/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_4ff5667293092119_t6` | Attack with Uncle Iroh, 12 | 3/32 | 1 | Accept, `search_solvable` |
| `tla_61bf358b656e4ff5_t7` | Attack with Vengeful Villagers, 6 | 0/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_9e1b14d4da8ec7a1_t10` | Attack with Jeong Jeong's Deserters, 14 | 3/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_a1d7587bc439f21e_t6` | Target the opponent with Lightning Strike, 6 | 0/32 | 8 | Accept, `search_solvable` |
| `tla_c85210e95c82a7b6_t6` | Target Master Piandao with Sold Out, 2 | 5/32 | 1 | Accept, `search_solvable` |
| `tla_e8edb245bc9b9e4f_t6` | Attack with Aang, the Last Airbender, 9 | 3/32 | 8 | Accept, `search_solvable` |
| `tla_fe825bf413d3f152_t9` | Attack with Ally, 7 | 0/32 | 1 | Stopped during Flat MC |

The Sold Out position moved from `beyond_flat_mc` in pass 8 to
`search_solvable`. The pass 8 validator also solved 1/1 Flat MC deals on
the native extension used for pass 9.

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

Pass 9 ingested the cached 6 MB in 445.47 wall seconds and 127.61 user CPU
seconds on the shared host. Pass 8 took 354.58 wall seconds and 139.03
user CPU seconds. Pass 7 took 698.35 wall seconds and 151.11 user CPU
seconds.

The seven completed offline checks totaled 305.12 per-file wall seconds
and 109.73 user CPU seconds. The Ally check was stopped at 126.50 wall
seconds and 44.35 user CPU seconds after RSS reached 1.76 GB. A process
sample placed it in native `CoupledSearch::visit` during a Flat MC random
playout. The same position file passed the pass 8 offline check. To
reproduce with the pass 9 engine, run

```sh
uv run python -m manabot.tactics.ingest verify --set TLA \
  .runs/mtg539-library.xPe0Ac/tla/positions/tla_fe825bf413d3f152_t9.json
```

The eight retained positions used 27,123 proof nodes across 22 deals.
Tracking library access inside the shared proof eliminated 14,640 separate
draw-probe nodes on those positions. As in pass 8, only the Jet's Brainwashing
and Aang positions needed eight deals. The Accumulate Wisdom regression
passed the old verifier on deal 0. The library check now attempts deal 1
and finds that Lightning Strike cannot be selected from the offered cards.

Pass 6 took 97.28 wall seconds and 88.29 user CPU seconds for ingestion,
then 69.65 wall seconds and 65.73 user CPU seconds for offline verification.
Pass 5 took 368.72 wall seconds and 197.13 user CPU seconds for ingestion.
The two 11-position runs before the defense and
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
| 100 | 0.65 MB | 48 s | 14 s | ~12 | ~1 |
| 1,000 | 6.5 MB | 8.1 min | 2.3 min | ~118 | ~9 |
| 5,000 | 32.6 MB | 40 min | 11.5 min | ~592 | ~43 |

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
`1655e6231`. Pass 7 follows the MTG-535 sync at `7ead52ad4` and adds
completion deduplication and budget reservations in `f9ab393b9`. Pass 8
uses the shared proof and stops refuted completions in `d927070f0`. Pass 9
tracks library access in the shared proof in `4707b8edf`. The eight-position
runs used Python 3.13.15 on arm64 macOS.
Pass 9 used managym extension SHA-256
`2312a5fb419e19c38b5bbe4ec0804a58eaa1e3d904b7768733f675d53f049ce3`.
Passes 6–8 used managym extension SHA-256
`ebe112d45c64e82bed93b3109e7dd8fb454d794485274c3b1a727d539d819faf`.
Pass 5 used
`8e9e8a1e815bcec26f4461503593a51d0f1719b993570d893756cb3a7b7776a3`.
Use the November 30 cache with the retrieval-date sidecars, the
`cards.csv` and `abilities.csv` lookup tables, and the coverage HTML and
replies. The cached 6 MB archive SHA-256 is
`d16da3d025ac0676afba4b49b61a62fbd96dd0046ab967c395b235ad75c458fc`.
The source survey script and metrics are in `.runs/mtg539-survey.RkdqgI/`.
The latest funnel, replay audit, proof-node comparison, and per-file
verification logs are in `.runs/mtg539-library.xPe0Ac/`. Pass 8 is in
`.runs/mtg539-deviations.ORNpxE/`, pass 7 is in
`.runs/mtg539-distinct.qegaQH/`, pass 6 is in `.runs/mtg539-ranked.GtvZ7G/`,
and pass 5 is in `.runs/mtg539-faithful.AEZRGY/`.

| Latest TLA output | SHA-256 |
| --- | --- |
| Checksum list | `44dd3cf02f576f3a68174ba59bd12d66edab67c40d086be74b8cc81ee0dce685` |
| `candidates.jsonl` | `e408705edfdf6e421e570326cea2727a3ac5203057cab2caf28d47b12d3b2ea6` |
| `gaps.json` | `c33d9548e7975b276275550d23a6c6cc9a4c4bc6f3996b95ce7ba481ab4391f2` |

```sh
mkdir -p .runs
run_dir=$(mktemp -d .runs/mtg539-library.XXXXXX)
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
