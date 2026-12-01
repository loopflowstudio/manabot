# Comprehensive Rules examples

## Pass 1 first runs

The November 6, 2026 Wizards edition and the ledger have the same 278
(rule, ordinal) keys in the same order.

| Example | First failure |
| --- | --- |
| 510.1c #1 | The fixture assumed a blocker declaration order. It now submits both blocks in the offered order. |
| 601.2c #1 | The engine offered a cast with one legal creature for a clause requiring two distinct creatures. Cast admission now checks the clause's minimum. |
| 603.2c #1 and 603.10a #1 | The fixture tried to pass priority while paying generic mana. It now finishes payment before passing. |
| 603.8 #1 | The fixture helper put a second Forest into hand. It now plays the sole card already in hand. The corrected run exposed an engine bug. Stabilization missed transient emptiness during discard then draw. The faithful test is ignored under MTG-611. |
| 605.2 #1 | The fixture left the zero-mana output pending. It now takes that output before checking the tapped source. |
| 608.2d #1 | The fixture tried to pass priority while paying generic mana. It now finishes payment before passing. |

The ledger guard also rejected a mechanic field left behind when the
603.8 row was converted to a test reference. The field was removed.

The 16 active rules examples and the ledger guard passed against the final
engine in debug nextest. All five existing-card examples passed their first
debug nextest run. The adjacent casting checks passed with the cast admission
fix. Full acceptance and the Python extension refresh are scheduled for Pass 4.

The guard rejected a `tested` reference after its source acquired the
`#[ignore]` marker. The synchronized ledger row is `bug`.

| Scope | Tested | Bug | Needs | Out of scope | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 278 examples | 21 | 1 | 30 | 56 | 170 |
| 83 examples in the core sections | 21 | 1 | 30 | 5 | 26 |
