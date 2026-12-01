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
- The original Lost Days and its four Mirrorwing copies each keep the
  departed Hama's `paid by` reference, contribution and `Paid with` text.
  The constructed position fits the default 512 fact rows. Ayli keeps its
  departed payer's snapshot in policy and text and resolves using the last
  known toughness.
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
- `e074bbe45` gated payer snapshots on `ContextRead::PaidCost` (review option
  1a). Four focused native receipt tests and all 19 Python tests for the pinned
  pilot, effect-execution inputs and heuristic passed with the rebuilt CPython
  3.13 debug wheel.
- The original MTG-540 R2 receipts have not been replayed. The Voyage and Lost
  Days regressions use constructed positions.

## Next pass: one payer-read test per frame

The concept review at `6c0b30a51` (`scratch/concept-review.html`) found
`e074bbe45` built option 1a but applies "the frame's program reads what
paid" three different ways. Headless choices, reversible, marked for
ship-review:

- **f1, review option 1a.** A resolution frame keeps the payer snapshot when
  the work it still owes reads `PaidCost`: its `queue`, its iteration and the
  instruction held by the decision that suspended it (`ChooseObject`'s chosen
  instruction, `SelectCards`, a payment's `if_paid`). `Decision` names the
  instructions it holds in one place; the frame test
  (`effect_execution.rs:1612`) and the obligation projection read that list.
  Add one constructed native test: a `Chosen` instruction with a `Paid`
  amount, paused on its choice, keeps the payer's snapshot and text. Passed
  over: 1b (write the payer unconditionally on resolution frames; restores
  unread snapshots on every frame of the chain) and 1c (ship and file a Task;
  the rule then fails silently when such a card is authored). Stack and
  announcement frames are unchanged; Lost Days must still fit 512 facts.
- **f2, review option 2a.** `Decision::Payment`
  (`effect_execution.rs:1846`) and `SpendCompletion::Resolution` (`:1690`)
  test `if_paid` against the in-progress payment's receipt, but `Paid`
  resolves from `frame.spent`. Trace whether a resolution payment's receipt
  joins `frame.spent`. If it does, keep the test and cover one branch; if not,
  pass `false` and delete both expressions.

The pass reruns the focused Rust tests (payer receipts, Voyage, Lost Days,
Ayli) and, if the encoder output changes, the 19 Python pinned-pilot,
effect-execution input and heuristic tests on a rebuilt debug wheel.

## Deferred findings

- Three spellings of one card in a frame: `pre-event object`, raw
  `last known definition` id and `copy definition`. Dropping the raw id
  changes stored pilots' inputs and needs a declared pinned-pilot break;
  it belongs with the next minor release's removals.

## Delivery

Refresh the title and description of PR #668 during delivery. Lead with
catalog-copy compaction and payer snapshots kept only for paid-cost readers,
and describe each continuation frame as carrying its own last-known facts.
Report that the constructed Lost Days position fits 512 facts and that the
original MTG-540 receipts were not replayed. The current body still describes the dropped cross-frame pointer and
`last known in frame` token. Engine Budget and the broad suites run in CI.
