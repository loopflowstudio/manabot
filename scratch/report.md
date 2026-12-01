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

## Pass 2 first runs

Nine of the ten new rules examples passed on their first executable run.

| Check | First failure and disposition |
| --- | --- |
| 111.4 #1 | Dwarven Reinforcements created two Dwarf Berserkers with the right subtypes. Their in-game names lacked the Token suffix. The faithful test is ignored under [MTG-612](https://linear.app/loopflow/issue/MTG-612/derive-unnamed-token-names-under-cr-1114). |
| Disa's graveyard trigger | The scenario moved a card and stopped while the trigger was queued. It now steps through trigger placement and resolution, and checks that neither an opponent's graveyard arrival nor a departure from the battlefield queues the trigger. |
| Scryfall conformance | The fixture selection included the Tarmogoyf token row and omitted Sorin's Thirst. The fixture now contains exactly the 12 new real cards. |

Viridian Joiner's immediate mana output reads the source's current power and
can produce zero. Chameleon Colossus checks the power at resolution before
applying its bonus. Disa's nonbattlefield graveyard trigger uses an optional
source-zone exclusion. Tarmogoyf and its named token share one definition of
their Oracle characteristics.

| Scope | Tested | Bug | Needs | Out of scope | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 278 examples | 30 | 2 | 30 | 56 | 160 |
| 83 examples in the core sections | 30 | 2 | 30 | 5 | 16 |

The final focused debug nextest run passed all 26 selected checks, including
the nine active new examples, Disa's graveyard trigger, the ledger guard,
Scryfall conformance and printing checks, and the trigger and token
observability guards. The Python rebuild, downstream fixture refreshes and
full acceptance remain scheduled for Pass 4.

## Pass 3 first runs

| Check | First failure and disposition |
| --- | --- |
| 111.12 #1 | Mimic Vat moved the new imprint to exile, but checked the discard-specific binding before returning the old imprint. It now checks the move binding and schedules an end-step trigger only when a token was created. |
| 601.3a #1 | The fixture expected X of 1 and 3. Its pool could also pay X of 5 by spending green mana on generic cost. The test now checks all three odd values. |
| 704.4 #1 | Maro survived and had 7 toughness after the draw. The transient empty hand failed to queue a state trigger. The full scenario is ignored under the same [MTG-611](https://linear.app/loopflow/issue/MTG-611/detect-state-triggers-during-resolution-under-cr-6038) as CR 603.8 #1, and Maro's survival has an active check. |
| Dryad Arbor | The definition had the Forest subtype but no intrinsic mana registration. It now declares the same green mana output as Forest. |
| Trigger observability | The runtime catalog lacked symbols for the generic block and cycle triggers. The runtime vocabulary now supplies them. |

Worms of the Earth's upkeep ability requires an ordered optional payment that
can offer two land sacrifices, damage or passing. The two examples that
depend on Worms, CR 101.2 #1 and CR 608.3e #1, remain `needs` for that choice
and the land prohibitions. Dryad Arbor has a complete definition and a
directed land-play test.

Hand-size changes have their own layer-cache revision. The existing inline
`Game` limit required moving diagnostic card identities to an optional
shared allocation. The capture regression check passed with that storage.

| Scope | Tested | Bug | Needs | Out of scope | Unreviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 278 examples | 43 | 3 | 32 | 56 | 144 |
| 83 examples in the core sections | 43 | 3 | 32 | 5 | 0 |

Pass 3 adds 15 real cards and brings the Task total to 27. The Scryfall
shell fixture includes all 27. Printing tables, the Python extension,
Academy openings and active conformance receipts are scheduled for Pass 4.

The final debug nextest integration run passed all 22 selected checks,
including the 13 active new examples, ledger, Scryfall conformance and
observability. Carth's test also checks that losing planeswalker type leaves
the printed loyalty cost in effect. The earlier focused run passed both
blocker-solver comparisons and the capture regression check. Formatting
passed for the changed Rust files.
