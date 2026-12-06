# Conformance fixtures

Current-world (w17) corpora with executable consumers:

- `semantic-kernel-w17-v6/` — seeded cases (`manifest.json`) whose regenerated
  traces must match the per-case `trace_sha256` in
  `evidence-fold-grant-division.json`.
  Property and Phase-matrix checks run alongside them
  (`managym/tests/semantic_conformance_tests.rs`, CI fuzzing and
  [ability coverage fuzzing](../managym/README.md#ability-coverage-fuzzing)).
  A drifted case is written to `target/semantic-conformance/semantic-kernel-w17-v6/`;
  inspect a drifted case or any `fuzz`/`coverage` `FailureReceipt` with
  `cargo run --manifest-path managym/Cargo.toml --bin semantic_conformance -- replay <file>`,
  and re-record an accepted change with
  `... -- record --root <staged-corpus>` using a copy of the manifest and Phase matrix.
  A timeout receipt replays its recorded actions under the watchdog's
  process CPU budget on Unix or wall budget elsewhere. Coverage's partial
  report names the stopped card and lists untouched front-face keys in `not_run`.
- `authored-match-w17-v2/` — the authored-match authority receipt
  (`conformance.authored_match_receipt`, `scripts/generate_authored_match_receipt.py`).
  Its declared policy uniformly chooses strategic offers and explicitly uses
  automatic payment at source-only decisions; directed payment tests cover manual taps.
- `authored-match-parity-w17-v2/` — Academy live/headless replay parity
  (`scripts/verify-authored-match-parity`). The live check captures engine
  checkpoints through `conformance/authority_probe.py`.

Frozen historical w17 receipts retained unchanged (bound to the revision that
recorded them, with no active verifier script):

- `public-commitment-parity-w17-v1/` and `public-commitment-parity-w17-v2/` —
  historical Academy public-commitment parity receipts.

The active `fold-grant-division` receipts bind the engine after Layer-6
activations moved to one `AbilityGrant` record and Biogenic Upgrade moved to
the shared `TargetDivision` program. The catalog digest and rules-state
witnesses move without a match-state hash version change. The 14 semantic
cases retain their 2,810 commands and outcomes. The authored Academy match
retains its 174 Commands, offers, events and winner, and live, headless and
persisted replay agree across 1,050 viewer comparisons.

The historical `fin-2-structured-choices-trigger-identity` receipts bind the
second Final Fantasy cohort (48 cards and three tokens) on top of the trigger
identity changes.

The historical `trigger-identity` receipts cover modal triggers moving to
`TriggerProgram::Modes` and triggers retaining their event, acquired slot
and departed-spell copy choices. The semantic receipt also records the focus
change in `elemental-163`: after command 76, focus names Eyetwitch's
resolving Learn trigger instead of the departed Eyetwitch.

The historical `pending-ability-focus` semantic receipt isolates the focus
change. Compared with `fin-1-core-prepared-phase-in`, only that checkpoint's
action-space digest and the enclosing trace digest change.

The `fin-1-core-prepared-phase-in` receipts bind the first Final Fantasy
cohort and its turn-history fields alongside the creature-type replacement,
deathtouch, and prepared-spell phase-in fixes. Definition IDs move with the
name-ordered catalog. All 14 semantic cases retain their 2,810 commands and
outcomes. The authored Academy match retains its 174 Commands, offers,
presentation events and winner. Live, headless and persisted replay agree
across 1,050 viewer comparisons.

The `artifact-creature-types` receipts bind the catalog after The Mechanist,
Aerial Artisan and Sanguine Statuette gained creature-subtype replacement
(CR 205.1b). The 14 semantic cases retain their 2,810 commands and outcomes.
The authored Academy match retains its 174 Commands, offers, presentation
events and winner, and live, headless and persisted replay agree across
1,050 viewer comparisons.

The `valakut-other-mountains` receipts bind the catalog after Valakut,
the Molten Pinnacle counts five Mountains other than the entering one
(CR 603.4), on top of the `library-reveal-shuffle-boundaries`
engine. Only the catalog digest and the state and trace hashes that
include it moved. The 14 semantic cases retain their 2,810 commands and
outcomes. The authored Academy match retains its 174 Commands, offers,
presentation events and winner, and live, headless and persisted replay
agree across 1,050 viewer comparisons.

The `library-reveal-shuffle-boundaries` receipts bind the engine after
library cards revealed during a resolving instruction became new objects when
reordered or shuffled (CR 701.20d), and after Cruel Tutor, Campus Guide, Loyal
Tutor and Old Thrush moved to the excluded-card `Effect::ShuffleAndPlace`
(CR 701.24b). The 14 semantic cases retain their 2,810 commands and outcomes;
their trace and terminal state digests move. The authored Academy match
retains all 174 Commands, offers, presentation events, viewer observation
digests and its winner; only the rules-state witnesses move. Live, headless
and persisted replay agree across 1,050 viewer comparisons.

The `unified-cost-modifications` receipts bind the catalog after spell
and activation costs moved to `CostModification`, on top of the
`cant-block-static` catalog. Match-state hash version 42
includes the catalog digest, so the catalog change moves the recorded state
and trace hashes. The 14 semantic cases retain their 2,810 commands and
outcomes. The authored Academy match retains all 174 Commands, offers,
viewer presentation events and its winner. Viewer 0's live observation
digests change from revision 111 onward, where decision memory captures the
new cost program on Allies at Last. The parity receipt covers 1,050 viewer
comparisons across live, headless and persisted replay.

The `cant-block-static` receipts bind the catalog after three Crimson
Vow creatures that can't block moved to the shared static restriction. All 14
semantic cases retain their command counts (2,810 total) and outcomes; only
trace, state and content digests moved. The authored Academy match retains its
174 Commands, offers, presentation events and winner, and live, headless and
persisted replay agree across 1,050 viewer comparisons.

The `hob-3-4-skip-empty-combat` receipts cover both Hobbit batches and
CR 508.8. All 14 semantic cases retain their command counts (2,810 total)
and outcomes from `hob-4-adventures-skip-empty-combat`. The authored Academy
match retains its 174 Commands, offers, viewer presentation events and winner.
Live, headless and persisted replay agree across 1,050 viewer comparisons.

The `hob-4-adventures` receipts bind the catalog with 32 additional Hobbit
cards. All 14 semantic traces retain their command counts (2,810 total) and
outcomes, with new trace and terminal state digests. The authored Academy
match retains its 174 commands, offers, presentation events and winner.
Its semantic events use the current catalog's definition IDs.

The `hob-4-adventures-skip-empty-combat` receipts capture CR 508.8 on the
expanded catalog. The authored Academy match preserves its 174 commands,
chosen offers, presentation events and terminal board. The live, headless
and persisted replay surfaces agree.

The `hob-2-play-permissions` receipts cover the second Hobbit batch
(amass, recruit, draw replacements and replacement-triggered reflexive
abilities) and the shared play permission and hand size programs.
Match-state hash version 42 encodes the shared terms, exact permission
routes and announced stack departure. The `play-permissions` and
`fra-special-guests-hob-batch-1-vow-commons` receipts retain their original
catalog evidence.

The `hob-2-play-permissions-ability-resolution` semantic receipt records
abilities on the stack during suspended resolution. Eleven of its 14 trace
digests differ from `hob-2-play-permissions`. Command counts, outcomes and
terminal state hashes match for every case.

The authored Academy authority and parity receipts for `hob-2-play-permissions`
also capture stack residency. Rules state changes at four suspended choices
(revisions 53, 66, 71 and 90). The program inventory adds Water Tribe
Rallier's activation at revision 66 and Compassionate Healer's trigger at
revision 71. Decision-memory records 23, 27, 32 and 39 retain the resolving
ability's source, changing viewer 0's live digests from revision 53 through
the terminal checkpoint. The 174 Commands, offers, events and terminal rules
witness match the original recording.

Match-state hash version 41 covers day or night and the completed turn's
active seat, casts and player histories, including combat damage dealt to
players and +1/+1 counters put on creatures. The `fra-rules-examples-vow-combined`,
`fra-rules-examples-vow`, `vow-day-night` and `fra-rules-examples` receipts
retain their original evidence. The earlier `cr-effects-fra-history` receipts
retain version 40. The `cr-effects-cast-counts` and `cr-effects-turn-history`
receipts retain version 39, the `cr-effects-token-names` and
`cr-effects-pending-copies` receipts version 38, and the
`cr-effects-announcement` receipts version 37. The authored trace takes two
explicit keep Commands, then follows the seeded priority line.
Generate its authority with `uv run --extra dev python -m scripts.generate_authored_match_receipt`
and bind its SHA-256 and terminal state digest in
`conformance/authored_match_parity.py`. Generate the parity receipt with
`uv run --extra dev python -m conformance.authored_match_parity write`.
Earlier receipts and public-commitment evidence remain bound to the revisions
that recorded them.

Earlier worlds' corpora (semantic-kernel w8–w15, authored-match and parity v1
through w11, public-commitment-parity-v1, the Learn w4 cohorts) are archived
byte-for-byte in S3 under `experiments/data/archive/conformance/`; see the
[repository archive](../docs/development.md#retained-evidence-and-archived-corpora) for the fetch command. They
verify only at the revision that recorded them.

The preceding semantic-kernel w17 v1–v3 corpora and authored-match/parity w17
v1 receipts are retained unchanged as evidence. The current versions bind
the catalog containing Release to Memory, Lita and their distinct tokens;
semantic-kernel w17-v4 also hashes viewer-known library positions, which v3's
state hashes predate. Its commands, action spaces and pending choices equal v3's.

Semantic-kernel w17-v5 records the default priority surface with choice-output
mana floats disabled and automatic payment from simple choice-output sources.
The v4 corpus retains its original commands and evidence.

The first semantic-kernel w17-v6 corpus used `MATCH_STATE_HASH_VERSION` 17,
which added the object that produced each pooled unit of mana and each unit a
payment spent. Mana made while a cost is being paid pays toward it at once,
so a pending payment's owed cost and receipt, and the offers after a tap made
during it, differ from v5's; the v5 corpus is retained unchanged.
