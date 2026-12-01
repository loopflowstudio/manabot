# MTG-554: compact catalog copies in continuation frames

## Outcome

Each continuation frame carries the last-known facts it reads, once per object
within the frame. Departed and pending copies use viewer-safe catalog
references and ordered copy exceptions when those reconstruct the copiable
form. One projection walks the stack, announcement, caller chain and triggers
in viewer-visible order and supplies both policy tokens and requested text.

The 2026-12-01 direction for PR #668 selects Option A. Drop the proposed
cross-frame snapshot addresses and the associated runtime token. MTG-584 owns
fact capacity sizing. The existing v11 layout, checkpoint vocabulary and
pinned-pilot recording are the compatibility baseline.

## Encoding

- The same writer handles departed copies and pending token creation. A
  catalog match must reproduce the printed characteristics and face
  relationship after inherited exceptions. A shown face, a copied source's
  face or a meld result can supply the catalog row.
- The program writes a `copy definition` reference where needed and lists
  inherited exceptions before pending creation exceptions. For an off-catalog
  form, the full definition already includes the inherited exceptions, so
  the program lists only the pending exceptions.
- Decision context requests text when building frames. Decision capture adds
  text after hashing the policy observation. The debug projection checks
  that the text pass reproduces the policy tokens.

## Verification

- Uncharted Voyage and its child Surveil each join the departed Ran and Shaw
  token to its catalog row and carry the Nonlegendary exception. Both frames
  carry the snapshot and contribute text.
- The original Lost Days and its four Mirrorwing copies each carry the
  departed waterbend payer and the reference used by that spell's receipt.
- A cast caller can hold two departed objects of the same definition while the
  announcement independently describes the one it reads. The text pass still
  agrees with the policy pass.
- Native tests cover pending and departed catalog copies, off-catalog and
  single-faced fallback, pending exception order, meld and stacked damage.
  The pinned-pilot and effect-execution consumer tests use the rebuilt engine.
- Option A in `b978b2d8c` passed 17 focused debug Rust tests. Its execution
  label registry matches `main`.
- The rebuilt CPython 3.13 debug wheel passed all 19 tests in the pinned-pilot,
  effect-execution input and heuristic files. The pinned pilot retained its
  recorded game and policy outputs.

## Preceding passes

- `2bfc66fbe` implemented the earlier shared-snapshot design.
- `998c5e2e8` and `72d649764` compacted copiable forms and checked fallback,
  meld and the order of pending exceptions.
- `f1d062d97` recorded 19 passing Python consumer tests, byte-identical Academy
  demos, and navigation fixtures differing only in generated match ids and
  frame hashes. These checks preceded Option A.
- `fa682841b` centralized frame projection and passed 22 focused Rust tests
  with the earlier shared-snapshot design. The QA pages in scratch record that
  design's results.
- The original MTG-540 R2 receipts have not been replayed. The Voyage and Lost
  Days regressions use constructed positions.

## Next pass: write a payer's snapshot only where the frame reads it

The concept review at `37bf1b7e6` (`scratch/concept-review.page.html`) found
the plan's own rule unapplied to receipts: `Projection::receipt`
(`managym/src/agent/effect_execution.rs:746`) calls `object("paid by", …)`,
which always appends the departed payer's snapshot. The source and triggering
object are gated (`reads_source_lki`, `reads_triggering_object`, ~:1486). So
Lost Days and four copies still write five unread Hama snapshots, which matches
the Task's second reproducer (562 > 512; not re-measured). The Lost Days test
(`managym/cards/tests/cards/tla.rs:1757`) asserts that repetition.

Choice (review option 1a, taken headless; marked for ship-review): `receipt`
always writes `contribution` and the `paid by` reference; it adds the
snapshot only when the frame's program reads `ContextRead::PaidCost`
(`ObjectSelector::Paid`). Passed over: 1b, leaving it all to MTG-584, which
pays every time for facts nothing reads; 1c, a separate Task, which ships
the reproducer unfixed. Reversible: it removes tokens and adds no vocabulary.

- Add `reads_paid_cost` beside the two predicates. `stack_object_reads`
  (:1431) returns `false` for spells today; make it inspect a spell's own
  effects. Resolution and announcement frames use the same test.
- Text keeps `Paid with: …`; only `Last known …` drops where unread.
- Rewrite the Lost Days test: five frames keep the `paid by` reference and
  carry no snapshot; assert the observation's fact count fits the default.
- Add a test where a `Paid` reader (e.g. a sacrifice-power payoff) keeps the
  snapshot. Rerun the pinned-pilot and effect-execution consumer tests.

## Deferred findings

- Three spellings of one card in a frame: `pre-event object`, raw
  `last known definition` id and `copy definition`. Dropping the raw id
  changes stored pilots' inputs and needs a declared pinned-pilot break;
  it belongs with the next minor release's removals.

## Delivery

Refresh the title and description of PR #668 during delivery. Lead with
catalog-copy compaction and describe each continuation frame as carrying its
own last-known facts, and say whether the Lost Days position fits 512
facts. The current body still describes the dropped cross-frame pointer and
`last known in frame` token. Engine Budget and the broad suites run in CI.
