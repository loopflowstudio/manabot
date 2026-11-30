# Real games to verified tactical positions

The prototype verified **11 positions from 921 mythic 17Lands games** in a
cached Avatar Premier Draft sample. Three positions test spell targets and
eight test attack choices. Nine passed suite validation, and ten held
against all legal defenses from the tested decision on the reconstructed
deal. Written Pro Tour coverage yielded six sourced fragments from 17
reported games and zero verifiable positions.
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
| TLA, 6,000,000-byte prefix | 921 | 109 | 35 | 12 | 11 | 10 |
| TLA, mixed run prefix | 95 | 5 | 1 | 1 | 1 | 1 |
| Written coverage, mixed run | 17 | 7 | 0 | 0 | 0 | 0 |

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
Recorded blockers and damage remain source evidence alongside that line.

The mixed command read 1,121 complete TLA archive rows from its 650,000-byte
prefix and six cached coverage documents. It emitted 12 rows, including one
invalid extraction whose 17-word Kyoto excerpt exceeded the 16-word cap.
None of the six remaining coverage rows had both entry life totals. Three
had both registered main decks. In the Chicago spot check, the cited attack
preceded an unspecified finish. A matching excerpt establishes attribution,
and this case shows why it cannot establish the claimed lethal line. The
mixed run's one proof also appears in the 6 MB result.

All eleven emitted positions use a prelude. The ingester first tries the
whole turn, then checks eligible hero decisions in ascending order before
blockers, within 50,000 proof nodes per turn. It records where the test
starts, the traps from that point, and the full reconstructed winning
line. Controls include a search for draws, with seven additional deals
required if the first search cannot rule them out. The eleven emitted
source turns had no recorded extra draw.

The all-response check follows the reference until a different opponent
reply, then searches for a legal winning continuation. Different
multi-blocks can open a combat damage assignment prompt. The earliest
proved Uncle Iroh attack was refuted after exploring 143 terminal
branches. The attack with Jeong Jeong's Deserters held across the search,
which visited 30 terminal branches. The analysis applies to the
reconstructed deal with the basic-land hidden hand.

### Suite validation

All 11 emitted files went through `manabot.tactics validate`. Nine
received `accept`, including both targeting decisions identified in the
concept review. The other two received `modify` because their random solve
rate exceeded 0.20. The cut is the zero-based hero move in the full
reconstructed line. Suite random counts use the validated deal seeds.

| Position | Tested choice and cut | All responses | Suite random solves | Proof deals | Suite verdict |
| --- | --- | --- | ---: | ---: | --- |
| `tla_0fd353e6197f1788_t6` | Target the opponent with the second Lightning Strike, 4 | Forced | 0/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_4ff5667293092119_t6` | Attack with Uncle Iroh, 7 | Refuted | 0/32 | 8 | Accept, `beyond_flat_mc` |
| `tla_61bf358b656e4ff5_t7` | Attack with Vengeful Villagers, 6 | Forced | 0/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_8595d07be3822ce4_t7` | Attack with Ozai, the Phoenix King, 2 | Forced | 1/32 | 1 | Accept, `search_solvable` |
| `tla_9e1b14d4da8ec7a1_t10` | Attack with Jeong Jeong's Deserters, 14 | Forced | 3/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_a1d7587bc439f21e_t6` | Target the opponent with Lightning Strike, 6 | Forced | 0/32 | 8 | Accept, `search_solvable` |
| `tla_c85210e95c82a7b6_t6` | Target Master Piandao with Sold Out, 2 | Forced | 5/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_e8edb245bc9b9e4f_t6` | Attack with Aang, the Last Airbender, 9 | Forced | 3/32 | 8 | Accept, `search_solvable` |
| `tla_eb2c0ee3cac456b3_t7` | Attack with Fire Nation Cadets, 8 | Forced | 10/32 | 1 | Modify, `too_easy` |
| `tla_fd4ba9917eac275e_t10` | Attack with Kyoshi Warriors, 11 | Forced | 10/32 | 8 | Modify, `too_easy` |
| `tla_fe825bf413d3f152_t9` | Attack with Earth Kingdom Jailer, 8 | Forced | 0/32 | 1 | Accept, `search_solvable` |

On the Lightning Strike example, `ingest verify` reported `accept`,
`beyond_flat_mc`, 0/32 random solves, and a forced win on the first deal.
The suite verdict command ran without `--admit`.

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
  Nation Cadets. Two turns reached activation matching and still failed it
  in the corrected funnel. Other candidates had earlier reconstruction
  blockers. Of the 35 reconstructed turns, 14 had no winning completion
  within the source constraints and nine reached the 50,000-node completion
  limit. One more replayed and exhausted its control search. Exact action
  order, targets, and block assignments would better constrain the search.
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

The cached 6 MB runs took 257.32 and 485.28 seconds of wall time and
174.55 and 187.62 seconds of user CPU time. The slower run overlapped
suite validation on the shared host. Ingestion took about 23–44 seconds
of wall time per verified output or 29–54 seconds per output that passed
suite validation. The separate validation of all 11 files took 474.61
seconds of wall time and 179.57 seconds of user CPU time. The cached mixed
runs took 13.77 and 12.34 seconds of wall time.

The earlier coverage run took 63.85 seconds with the HTML already cached
and four fresh Claude Haiku 5.5 calls. The calls used 24,346 input tokens
including cache reads and writes and 8,709 output tokens. The separate
prompt probe cost an estimated USD 0.00721140. Coverage cost per verified
position is undefined at zero yield.

The following estimates scale the observed ingestion wall times and yield
from the 921-game prefix. Byte sizes use decimal MB. Ordering, difficulty,
and deduplication could change yields farther into the archive. Written
coverage and other sets need their own measurements.

| Mythic TLA games | Compressed prefix | Cached wall time | Candidate turns | Verified | Suite accepts at observed yield |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.65 MB | 28–53 s | ~12 | ~1 | ~1 |
| 1,000 | 6.5 MB | 4.7–8.8 min | ~118 | ~12 | ~10 |
| 5,000 | 32.6 MB | 23–44 min | ~592 | ~60 | ~49 |

For 100 games, run one bounded replay prefix and inspect the full funnel,
including the recorded evidence for rejected turns. For 1,000, extend the
prefix, fingerprint the archive and lookup tables, and deduplicate by source
row hash before running the same controls. Run `validate` on the emitted
positions to measure the suite yield. For 5,000, stream complete rows from
the cached gzip once. Partition extracted turns into bounded worker batches,
reuse the catalog in each worker, and merge results in source order.
Checkpoint completed batches against the input digests and proof settings so
a retry reuses their evidence. That worker and resume design is a scale-up
proposal. The prototype publishes each run atomically to a fresh directory.

At the observed rate, 100 verified ladder positions would need about 8,400
mythic games before deduplication. A corpus of verified pro matches needs
better source records. A bounded digital VOD pilot can pair official decklists
with frames at turn entry and the decisive choice, then compare its manually
checked action order and completeness with the structured baseline.

## Reproduction

The corrected controls are in `6f47603d3`. The reruns used Python 3.13.15 and
the installed arm64 macOS managym extension (SHA-256
`8e9e8a1e815bcec26f4461503593a51d0f1719b993570d893756cb3a7b7776a3`).
Use the November 30 cache with the retrieval-date sidecars, the
`cards.csv` and `abilities.csv` lookup tables, and the coverage HTML and
replies. The cached 6 MB archive SHA-256 is
`d16da3d025ac0676afba4b49b61a62fbd96dd0046ab967c395b235ad75c458fc`.
The source survey script and metrics are in `.runs/mtg539-survey.RkdqgI/`.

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

Both pairs of cached output trees matched byte for byte. The trees,
timers, checksums, CLI probe, and full suite verdicts are in
`.runs/mtg539-controls.liagLq/`. The mixed run's one position matches
the same position in the 6 MB output.
[CLI documentation](../../docs/evaluation.md#tactics-ingestion)
