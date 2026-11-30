# Real games to verified tactical positions

The prototype verified **10 positions from 921 mythic 17Lands games** in a
cached Avatar Premier Draft sample. Eight fixed reference lines won against
every legal response from the tested decision with the reconstructed opponent
hand. Four of the ten passed the tactics suite's `validate` gate. An earlier
full-turn Earthbending Lesson position was the fifth distinct gate pass.
Written Pro Tour coverage yielded six sourced fragments from 17 reported
games and zero verifiable positions. The prototype establishes a repeatable
path from strong ladder games to suite candidates. Exact state and complete
reference lines for pro matches remain missing from the sources tested.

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

| Sample | Games | Candidate records | Reconstructed | Replay consistent | Verified | Fixed line wins against all responses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TLA, 6,000,000-byte prefix | 921 | 109 | 38 | 14 | 10 | 8 |
| TLA, mixed run prefix | 95 | 5 | 3 | 2 | 2 | 2 |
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
and this case shows why it cannot establish the claimed lethal line. The two
mixed-run proofs are already counted in the 6 MB result.

The early full-turn probe used a 10,000-node proof budget. One of 14
replay-consistent turns passed and 13 exhausted the budget. The current
ingester first tries the whole turn, then can replay the opening as a native
`prelude` and prove a later choice before blockers. It gives each attempt
2,500 nodes. All ten emitted positions use a prelude. Their controls prove
the win and refute the retained trap under the heuristic opponent. The
all-response diagnostic independently follows the fixed winning line on
that deal. It succeeded eight times and returned false twice. The search
does not establish that those wins hold with the historical hidden hand.

### Suite validation

Four default outputs with ingestion random solve rates at or below 0.20 were
run through `manabot.tactics validate`. All four received `accept`. The other
six exceeded 0.20 on the ingestion deal and were screened out before suite
validation. Suite random counts below use the validated deal seeds.

| Position | All responses on ingestion deal | Suite random solves | Proof seeds | Suite verdict |
| --- | --- | ---: | ---: | --- |
| `tla_fe825bf413d3f152_t9` | Yes | 4/32 | 1 | Accept, `search_solvable` |
| `tla_61bf358b656e4ff5_t7` | Yes | 0/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_4ff5667293092119_t6` | No | 2/32 | 8 | Accept, `beyond_flat_mc` |
| `tla_9e1b14d4da8ec7a1_t10` | No | 6/32 | 1 | Accept, `beyond_flat_mc` |
| `tla_b94f3d2f1f65a170_t9`, earlier full turn | Yes | 2/32 | 8 | Accept, `search_solvable` |

The earlier Earthbending Lesson position starts before the spell. The default
output with the same source key starts at the attack after the reconstructed
prelude and scores 10/32 on the ingestion deal. The two variants have
different file digests. The validation commands omitted `--admit`, so every
verdict here is evidence for review and the checked-in suite is unchanged.

## Highest-leverage gaps

- Animated lands blocked 31 distinct TLA candidates, including 20 with an
  animated Forest. A land name in the creature list signals the mismatch,
  while the source omits the live effect, counters, and often the object's
  provenance. Recover those facts from a more detailed record before adding
  a typed scenario edit for the effect.
- Ambiguous tokens blocked 15, including eight each for Soldier and Spirit.
  Attachment ambiguity blocked 13, including eight for Path to Redemption.
  Preserve a source token's variant and object identity when available and
  bind attachments by host. Native edits already accept an attachment target
  when moving a card onto the battlefield. The current ingester lacks the
  source host identity and the `Position` builder does not bind attachments.
- Unmapped Arena activations blocked 13. Record the activating object's
  identity and distinguish activations from triggers and mana payments before
  implementing cards for these gaps. Of the 38 reconstructed turns, 17 had no
  winning completion under the replay constraints and seven hit the 50,000-node
  completion limit. Four more replayed, exhausted the full-turn control
  budget, and yielded no proved later cut.
  Explicit action order, targets, and block assignments would constrain those
  searches. Counts across gap categories overlap.
- TLA needs richer state before more card definitions. FDN is the next
  high-overlap sample. Its five unmatched names were Condemn, Embercleave,
  Fiend Artisan, Grim Tutor, and Temporal Manipulation. Measure their impact
  on candidate rejection before prioritizing them. Historical and recent
  Standard measurements favor choosing a well-covered match before committing
  to implementing cards. The three Dragons of Tarkir fragments shared 29
  missing names from the finalist decks and reported plays. Even full card
  support would leave every observed coverage entry snapshot incomplete.
- Extend the shared position builder only for facts a source can supply. The
  current root is turn-one precombat priority. Direct phase, turn, stack, mana
  pool, graveyard-source, and library-order setup become useful after obtaining
  exact boundary facts and a line that depends on them. The measured TLA
  gaps put animation, token variants, and attachments first.

## Scaling the same TLA workload

The initial cached 6 MB run took 201 seconds. The two fresh reruns took
212.26 and 126.08 seconds of wall time, with 95.50 and 96.60 seconds of user
CPU time. That is about 13–21 seconds of wall time per verified output or
32–53 seconds per default output that later passed suite validation. These
rates exclude the suite-validation runs. The mixed run took 63.85 seconds
with source HTML cached and four fresh Claude Haiku 5.5 calls. The calls used
24,346 input tokens including cache reads and writes and 8,709 output tokens.
The separate prompt probe cost an estimated USD 0.00721140. Coverage cost per
verified position is undefined at zero yield.

The following are planning estimates from the 921-game prefix.
Byte sizes use decimal MB. Times extrapolate the two cached serial reruns.
Ordering, difficulty, and deduplication could change yields farther into the
archive. Written coverage and other sets need their own measurements.

| Mythic TLA games | Compressed prefix | Cached wall time | Candidate turns | Verified | Suite accepts at the observed default-output rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.65 MB | 14–23 s | ~12 | ~1 | <1 |
| 1,000 | 6.5 MB | 2.3–3.8 min | ~118 | ~11 | ~4 |
| 5,000 | 32.6 MB | 11–19 min | ~592 | ~54 | ~22 |

For 100 games, run one bounded replay prefix and inspect the full funnel,
including the recorded evidence for rejected turns. For 1,000, extend the
prefix, fingerprint the archive and lookup tables, and deduplicate by source
row hash before running the same controls. Keep `validate` as a separate step
after the cheap ingestion checks. For 5,000, stream complete rows from the
cached gzip once. Partition extracted turns into bounded worker batches,
reuse the catalog in each worker, and merge results in source order.
Checkpoint completed batches against the input digests and proof settings so
a retry reuses their evidence. That worker and resume design is a scale-up
proposal. The prototype publishes each run atomically to a fresh directory.

At the observed rate, 100 verified ladder positions would need about 9,200
mythic games before deduplication. A corpus of verified pro matches needs
better source records. A bounded digital VOD pilot can pair official decklists
with frames at turn entry and the decisive choice, then compare its manually
checked action order and completeness with the structured baseline.

## Reproduction

The 6 MB reruns used `174f2300f10934b25d809905815e3c6f936a5770`, the installed
arm64 macOS managym extension, and Python 3.13.15. Use the cache from November
30 for the recorded digests, including retrieval-date sidecars and the
`cards.csv` and `abilities.csv` lookup tables. Source refreshes can change
the output. The cached archive SHA-256 is
`d16da3d025ac0676afba4b49b61a62fbd96dd0046ab967c395b235ad75c458fc`.
The source survey's local measurement script and metrics are in
`.runs/mtg539-survey.RkdqgI/`.

```sh
mkdir -p .runs
run_dir=$(mktemp -d .runs/mtg539-evidence.XXXXXX)
for pass in a b; do
  uv run python -m manabot.tactics.ingest run \
    --source 17lands --set TLA --rank mythic --max-bytes 6000000 \
    --out "$run_dir/$pass"
done
diff -qr "$run_dir/a" "$run_dir/b"
for pass in a b; do
  (cd "$run_dir/$pass" && shasum -a 256 candidates.jsonl gaps.json positions/*.json) \
    > "$run_dir/$pass.sha256"
done
cmp "$run_dir/a.sha256" "$run_dir/b.sha256"
shasum -a 256 "$run_dir/a.sha256"
```

The two fresh trees matched byte for byte. Both checksum lists had SHA-256
`7fbc4a9d20cde6e1dca56d1596f344b213c68de0fe82bb3e61c0a36939145d30`.
The candidates SHA-256 was
`dedf42c5eccb171c3535d787ad89bec37e232a1f03f4c12f9708c2f47908af28`, and the
gap report SHA-256 was
`157cc5d9b78286973031e8b082f572788f977b0fae85185b7db0ed4356a4632e`.
The gap report and all ten positions also matched the earlier run. Candidate
rows changed across implementation passes because the current serializer
includes the diagnostic message and restores the turn prefix on trap lines.
The paired runs and checksum lists are in `.runs/mtg539-evidence.khZ3tV/`.

Run the same command with `--source mixed --max-bytes 650000` and a fresh
`--out` for the combined sample. It needs the cached coverage HTML and raw
replies for an offline rerun. Two cached mixed output trees matched byte for
byte. Their candidate and gap SHA-256s are
`9d135389952fc735310946f8ada635cbe174b457e7e28a827604f9581509b06f` and
`9d2312af6a51b4b95b9faee5f459cc364dc8ea9591e65b78e11ddfeb792767da`.

Two earlier offline `ingest verify` passes over the ten sorted position files
produced identical stdout SHA-256
`a3fae692e968a4c29b214ce3fb2a922e3f46e6ce8e507eedb0a8f60afa4ee7cd`.
Pass the four default files in the verdict table to
`uv run python -m manabot.tactics validate` to reproduce their suite checks.
The earlier Earthbending Lesson position can be reconstructed from the
focused output by restoring its opening and three earlier traps.

```sh
jq -S '
  .traps = [
    [{kind: "cast", card: "Teo, Spirited Glider"}],
    [{kind: "activate", card: "Meditation Pools"}],
    [{kind: "pass"}],
    (.prelude + .traps[0])
  ] | .win = (.prelude + .win) | .prelude = []
' "$run_dir/a/positions/tla_b94f3d2f1f65a170_t9.json" > "$run_dir/earthbending_full.json"
shasum -a 256 "$run_dir/earthbending_full.json"
uv run python -m manabot.tactics validate "$run_dir/earthbending_full.json"
```

The full-turn position SHA-256 is
`f7e304f358cd0537026b226572dd99339e7a30fdcb24626405bd0d57fa5106b3`.
The previous four-position and full-turn validation receipts are retained
locally at `.runs/mtg539-final-admission.aVETlm` and
`.runs/mtg539-admission.8clWlt`.
[CLI documentation](../../docs/evaluation.md#tactics-ingestion)
