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
  The constructed position fits 512 fact rows. Ayli keeps its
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

## Payer reads in suspended choices

- `504fa321b` uses the same decision instruction list for the frame's
  paid-cost read and the obligation projection. The frame checks its queue,
  iteration and decisions in its own scope.
- Completing a resolution payment adds its `if_paid` instructions to the
  queue. The payment obligation projects its contributions. The branch reads
  its payer snapshots from the original resolving receipt in `frame.spent`.
- Constructed native tests cover a paused `Chosen` instruction that reads a
  sacrificed creature's toughness and both resolution payment obligations.
  The announcement fixture now gives its spell a paid-cost read so it still
  checks the text and policy join when the caller stores two distinct
  departures of the same definition. The 13 focused projection tests and
  seven card regressions passed across two runs. Lost Days still fits 512
  facts.
- All 19 pinned-pilot, effect-execution input and heuristic tests passed on
  the rebuilt CPython 3.13 debug wheel. The pinned pilot reproduced its
  recorded policy and game outputs.

## Concept review at 082abd91c

The review (`scratch/concept-review.html`, read only, no reruns) finds every
concept aligned except the two below and requires no code change before
delivery. It traced the three caller-chain shapes and found no instructions
held outside the queue and decisions (`PendingManaOutput` reads no other
object). Its open question 1 (a planned card reading what paid for a payment
made during resolution?) takes recommended option 1a in this headless run:
none known, leave it until a card needs it; alternative 1b files a Task.

## Deferred findings

- Three spellings of one card in a frame: `pre-event object`, raw
  `last known definition` id and `copy definition`. Dropping the raw id
  changes stored pilots' inputs and needs a declared pinned-pilot break;
  it belongs with the next minor release's removals.
- `ObjectSelector::Paid` names only `frame.spent`; a resolution payment's own
  `PaymentProgress.receipt` is unreadable by its `if paid` branch. Pre-existing
  engine behavior, now documented and tested. Needs a rules-type change plus
  a card and test only when an authored card reads it; no Task now.

## Compression at e153cea3c

All 13 effect-execution unit tests passed on the final commit. Four focused
card tests passed for Voyage and Surveil, Lost Days, Ayli and the trigger mode
limited by source power. Verification for this refactor used native Rust tests.

## Delivery

After syncing with `main`, the Lost Days regression explicitly sets its fact
limit to 512. MTG-584 raised the default to 2,048.

Refresh the title and description of PR #668 during delivery. Lead with
catalog-copy compaction and payer snapshots kept only for paid-cost readers,
and describe each continuation frame as carrying its own last-known facts.
Report that the constructed Lost Days position fits 512 facts and that the
original MTG-540 receipts were not replayed. The current body still describes
the dropped cross-frame pointer and `last known in frame` token. Engine Budget
and the broad suites run in CI.
