# Coverage inventory — 2026-12-01

The [roadmap](roadmap.md) counts admitted Oracle identities and the
remaining gaps. The snapshot has no verified counts.

## Inputs

- Catalog at main `bde0e6578ef07e21241a0027cce7d5231b9076c8`. The
  `managym.content_pool("world")` and `managym.set_cards` exports came from the
  built MTG-544 checkout, whose `managym/cards/src` tree matches main
  (`256fce517a494d3b8b5b2692e9cf699e66d0f8c7`). The installed card digest was
  `f1600961e59b742494723f7b6c84aec809c5dd7f3d4d97874331d966587d79fc`.
- Scryfall Oracle Cards from 10:02:05 UTC, compressed SHA-256
  `48dc6bc64b6cd74f8bf9a9987f9e20cdbf3a463dbc0643dde822f680f60b8abc`.
  [Bulk index](https://api.scryfall.com/bulk-data/oracle-cards) · [Snapshot](https://data.scryfall.io/oracle-cards/oracle-cards-20261201100205.jsonl.gz)
- Scryfall Default Cards from 10:06:29 UTC, compressed SHA-256
  `147eb7bd2b20c6d339a91ffa8bafd3b650cd24d53b001b8afdb564b402a95d84`.
  [Bulk index](https://api.scryfall.com/bulk-data/default-cards) · [Snapshot](https://data.scryfall.io/default-cards/default-cards-20261201100629.jsonl.gz)
- CubeCobra plain-text lists retrieved December 1. Input hashes:
  - Elemental `a8db25f10af645ade2daeaaae46ad824b99030e281234ce55cdf5928fe717e99`.
    [Export](https://cubecobra.com/cube/api/cubelist/elemental)
  - Crucible `1ff63dd89a5ade3ae4b90115765b804f566340c809b2e1abc1497bfed7a059e7`.
    [Export](https://cubecobra.com/cube/api/cubelist/auto)
  - Gaelaria `c6b082bd32e3adc40405f291b89619e4db066c030597ee26bf87c533fbb38375`.
    [Export](https://cubecobra.com/cube/api/cubelist/sealed)

## Joins

For each eligible world-pool row, join its Scryfall printing UUID to the
printing's Oracle UUID. Resolve an absent printing UUID by exact Oracle
name or unambiguous face name. All 1,137 eligible rows joined one-to-one.
For per-set support the resulting definition key must also appear in
`managym.set_cards([code])`. All supported Standard entries in the per-set
counts passed that check. Cube export lines join by the same exact names,
retaining copy multiplicity and folding aliases to one Oracle identity.
Every cube line joined. The cube ledgers retain names, faces, copy counts,
Standard and Arena placement, and catalog keys. The primary batch is the
first delivery owner for each missing identity in the December snapshot,
in Standard sequence and then cube order. The same earlier owner and batch
appear in any later cube that shares the card. The row's tier and witness
come from a review of all faces against the native rules types. The ledger
links and prose name coverage evidence to produce when a card is built.

For Standard, require an Oracle `standard: legal` flag and at least one
released paper printing. Exclude all basic lands and auxiliaries such as
tokens, emblems, schemes, planes and art cards. Use release dates through
December 1. Remove an identity for rotation if it appears in a departing set
and has no surviving eligible-set printing. Membership rows can overlap.
This is a released-pool estimate of the post-rotation format. Future releases,
bans and reprints will change it.

For Arena, require a released printing tagged `arena` and a released
printing tagged `paper`, joined independently through the same Oracle ID.
The narrower Scryfall search `game:arena game:paper -t:basic` returned 13,998.
The cross-printing join includes paper cards distributed on Arena through a
different printing, which supplies the 15,765-card roadmap baseline. Assign
each Oracle ID once to the set code of its earliest Arena-tagged printing,
breaking release-date ties by set code. The TSV orders buckets by the
earliest Scryfall release date in their assigned set. The date is printing
metadata. Actual Arena onboarding dates can differ.

The Arena columns are disjoint. Give an identity to main first, then to
Stage 1 if it survives rotation, then to Stage 2 if it is in any of the
three cube snapshots. The remaining column is the Stage 3 queue. Counts
assume the cube lists are built as captured and exclude later release upkeep,
replacements in the lists, and VOW additions that would shrink the queue.

## Reproduce the snapshot

Put the original bulk files and plain-text cube exports above in a local
input directory as `oracle.jsonl.gz`, `default.jsonl.gz`, `elemental.txt`,
`auto.txt` and `sealed.txt`. For `catalog.json`, export
`{"pool": managym.content_pool("world"), "sets": {code: managym.set_cards([code]) for code in codes}}`
as JSON from the built snapshot checkout using `uv run python`. Use the
fourteen set codes in [the audit](tools/audit.py) as `codes`.

From the repository root, with the captured inputs under
`scratch/coverage-data`:

```sh
coverage_tools=.lf/wave/coverage/research/coverage-2026-12/tools
uv run --no-project python "$coverage_tools/verify_roadmap.py" scratch/coverage-data
uv run --no-project --with tree-sitter==0.27.0 --with tree-sitter-rust==0.24.2 python "$coverage_tools/enums.py"
```

[The verifier](tools/verify_roadmap.py) runs [the audit](tools/audit.py) and
[the cube ledger generator](tools/cube_ledgers.py) in a temporary directory,
then compares the counts and generated rows with the checked-in snapshot.
The verifier pins the three original ledger files by SHA-256. They supply
the reviewed mechanic cohort, primary rule family, tier, obligation and
uncertainty. The generator derives the delivery owner from the catalog and
ordered memberships, and the additional dependencies from each card's faces
and keywords. It reproduces all three JSONL files and the complete Arena TSV.

## Rules vocabulary measurement

The [vocabulary measurement](tools/enums.py) uses the intervals
`c59aeee0e..4b90ecd15` and `4b90ecd15..bde0e6578`. Parse enum declarations
throughout `managym/state/src` with the Rust grammar, skip test files and count each
`(enum, variant)` pair once. Include the variants generated by the
`Keyword` macro (14, 14, then 15). Exclude function-local/test declarations
and types outside the shared state crate. Keys removed over the two
intervals were 31 and 17. The stable denominator is the increase in Rust
card-source rows with a bare UUID string in `scryfall_id` (142 and 617). The proxy
misses definitions that set metadata through helpers. Current support uses
the runtime exports above.
