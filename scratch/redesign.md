# Scene, redesigned: text with blanks, and things that fill them

Converged design, 2026-12-03. Approved by Jack Heart. Replaces the per-decision
projection half of Scene (`managym/src/scene/`) while keeping the graph trunk,
`rules_tokens`, checkpointing (`4ced49b24`), recorded vector self-play
(`2dd665e6c`), and directed acceptance fixtures.

## What went wrong

Scene's nodes already modeled what a player sees, but its decisions mirrored
Rust's internal pause points (`Decision`, `PendingChoice`, `CostComponent`).
Each pause got its own prompt kind, offer roles, edge roles, and projection
function:

| Today | Count | Grows with |
| --- | ---: | --- |
| `PromptKind` words | 53 | every `Decision` / `PendingChoice` arm |
| `OfferRole` words | 56 | every distinct thing an offer can mean |
| `EdgeRole` words | 38 | every place the engine stores a chosen object |
| `scene/offers.rs` + `replacements.rs` | 2,478 lines | every card flow that pauses differently |

That is ~147 learned words restating, in a second private vocabulary, verbs the
program tokens already have (`Sacrifice`, `Discard`, `Behold`, `Tap`, `Exile`).
Each rare word is learned from scratch and seen only in its own decision. Every
new mechanic triggered another rewrite (~40 passes), and the trunk and value
head still never saw legal offers.

## Core idea

Rules text has blanks: *target creature*, *sacrifice a creature*, *X*, *choose
one*, *discard a card*, *scry 2*. Playing Magic is filling blanks.

### 1. Closed ontology: four node kinds, six edge kinds

```text
Scene  { nodes, edges, texts }
Node   { kind: Player | Object | Effect | Turn,
         columns, definition?, texts, count: f32, certainty: f32 }
Edge   { kind: answers | source | affects | attached | attacks | blocks,
         from, span?, to, literal?, offered: Option<action_index> }
```

**Node kinds (4 — closed):**
- **`Player`** (2): viewer and opponent (`life`, `is_viewer`, `active`,
  `library_count`, `hand_count`, `mulligans`, `kept_opening_hand`) plus
  floating mana pool text. No `PlayerFact` badges.
- **`Object`**: any physical card, permanent, token, spell, revealed card, read,
  or unseen deck `pool` entry in a zone (`zone`, `owner`, `controller`,
  battlefield stats when in play, `rank`, `count: f32`).
  *(May use separate internal column matrices for battlefield vs.
  off-battlefield objects so pool/hand cards do not carry zeroed P/T and combat
  columns.)*
- **`Effect`**: live non-card rules text — activated/triggered abilities on the
  stack, waiting or delayed triggers, continuous effects, resolving effects, and
  lightweight pile nodes for multi-card offers (`ChoosePile` / `PartitionPiles`,
  matching Arena's visible piles). Columns: `viewer_controls`, `stack_depth`,
  `x`.
- **`Turn`** (always 1): the game clock (`turn`, `phase`, `step`,
  `step_after_passes`, `remaining`) and a small fixed Comprehensive Rules
  rulebook written in program tokens (`priority`, `attackers`, `blockers`,
  `combat_damage`, `triggers`, `replacements`, `legend_rule`, `mulligan`,
  `cleanup_discard`). Closed by the rules; cards add verbs, never rulebook
  entries.

**Edge kinds (6 — closed):**
| Kind | Meaning | Replaces |
| --- | --- | --- |
| `answers` | `to` answers the prompt or instruction span. `label` names committed context. `literal` supplies an amount or offer text. | `Target`, `Selected`, `Paid`, `Candidate`, `Ordered`, `Inspected`, `Watches`, `Remembers`, `Holds`, `AssignedDamage`, `MayCast`, `TriggeredBy`, `RemainingTarget`, `InheritedTarget`, `TappedFor*`, `DiscardedForCost`, `BeheldForCost`, `ReservedSacrifice`, … (~30 roles) |
| `source` | an `Effect` (or copy/grant) came from this `Object` / `Effect` | `Source`, `GrantedBy`, `CopiedFrom`, `PreparedBy` |
| `affects` | a continuous/sustained effect applies to this target | `Affects`, `Sustains` |
| `attached` | Aura, Equipment, Fortification | `AttachedTo` |
| `attacks` | combat attacker → defender | `Attacks` |
| `blocks` | combat blocker → attacker | `Blocks` |

Scene puts the prompt on an existing node. `AnswerLabel` names committed
relationships and `AskTerm` names prompt terms. The Scene word table derives
from those enums and the enumerated terms used to construct offer text and
the rulebook, alongside the installed rules vocabulary.

### 2. Scene projects the current decision

`Action::ChooseMode` and `Action::SelectCard` serve many decisions.
The exhaustive `Decision` match under `managym/src/scene/` reads the pending
decision and its published actions together.

- **The ask.** The holder shows a short prompt program, which can include
  live text and the remaining cost or amount. A target choice can point into
  the holder's consuming instruction instead.
- **Committed context.** `answers` edges carry labels such as target, paid
  cost, inspected card, or pile member. The edge can also bind an instruction
  span and carry a numeric amount.
- **Legal offers.** Each encoded native action has one `answers` edge with
  its action index in `offered` and its choice text or amount in `literal`.
  Unfocused offers point back to the holder. Multi-card offers point to a
  pile node connected to its cards by `answers` edges.
- **Academy.** Live Scene checkpoints consume the same projection with the
  complete legal offer list. Academy's human decision surface continues to
  read its existing viewer projection.

### 3. Model: contextual spans and `offered` edges in per-block messages

Unchanged trunk shape: program encoder → cached card bank + runtime programs →
node projections → GraphGPS trunk (global attention + per-block bidirectional
edge messages) → offer scorer and value head.

Four model changes:
1. **Cached static card bank + packed native batch (build first).**
   Currently `manabot/scene/input.py::prepare_nodes` re-expands every node's
   printed catalog programs in Python and `encode_programs` re-runs the 2-layer
   program transformer over all printed card text on every `forward()` (35–95 ms
   single-scene CPU forward). Separate the static catalog bank
   (`card_bank[def_id]` + per-token states cached across inference/collection
   steps and deduplicated once per catalog in training) from short runtime
   programs, and emit flat packed Rust CSR buffers. This lands **before** `pool`
   nodes add 40–50 extra card nodes.
2. **Contextual span states.** Edge embeddings read the pooled contextual token
   states of `span` inside `from`'s encoded program (plus `literal` program and
   `is_offered` embedding) rather than bespoke role words.
3. **`offered` edges flow through per-block edge messages.**
   - Every trunk block exchanges messages along both committed and `offered`
     edges (`is_offered` bit added to edge binding). This gives **zero extra
     attention tokens** while letting board nodes and the value head see
     legality, castability, piles, and offered choices.
   - **Separate degree normalization:** normalize incoming `offered` messages by
     `1 / sqrt(in_degree_offered)` separately from committed edges so wide
     decisions (`NameCard`, 62 offers) never drown out committed `Target` or
     `Attacks` edges.
   - **Fallback arm:** full `Offer` nodes in the trunk remain the fallback if
     wide decisions need offer-to-offer attention.
   - **Viewer safety for future belief models:** drop all `offered` edges when
     encoding a board for MTG-659 hand/deck prediction.
4. **Readout and value:**
   - Offer edge logit uses concat/multiplicative interaction
     `score([h_from, h_to, e_binding, h_from * e_binding])` (avoiding
     additive-before-tanh cancellation on unfocused offers).
   - Value head reads the viewer's `Player` node and the `Turn` node.

### 4. Stacking and the unseen card pool

Every node carries a multiplicity `count`. Identical, unbound appearances
can share a node with `count = N`. Attention adds `log(count)` to the key
logits, and edge messages and pooled readouts weight by multiplicity.
Stacked scenes must match unstacked expansions in logits and value.

Known hand and library cards are ordinary `Object` nodes with a count and an
optional rank. In open-decklist games, the unseen copies of a definition appear
as one pool object. The pool subtracts disclosed copies once.

The belief experiment is deferred. It can introduce a probability of at least
one copy when hand predictors first supply uncertain counts. The proposed
sequence is a read-sensitivity check, sampled worlds with joint hand
correlations, and then training for soft counterfactual steering.

## What is traded away (inside the 1%)

- **Offer previews.** Offers no longer carry precomputed post-action remaining
  costs; the holder carries the current remaining cost and the next decision
  shows the updated balance. Kept: one `literal` program on an offer (unit
  spent, price differing from printed, amount, name, destination).
- **Distinct words for look-alike choices.** `Crew` and `Saddle` are both taps
  answering their respective cost tokens; `SacrificeCost`, `LearnDiscard`, and
  `Discard` share the printed `Sacrifice` / `Discard` tokens.

## Done when

1. **Speed baseline:** cached `card_bank[def_id]` + flat packed Rust batch cut
   single-scene CPU forward latency dramatically and preserve parity on existing
   fixtures before `pool` nodes land.
2. **Closed generic projection:** every existing Scene fixture (including
   Sublime Epiphany / Azula mode-to-target swap, Katara `ActivationX`, delayed
   triggers, replacements, retargeting, divided targets, combat, opening hands,
   learning, mana spends, foretell, manifest dread, paid costs) passes on
   `Player`/`Object`/`Effect`/`Turn` and six edge kinds with
   `PromptKind`, `OfferRole`, and per-decision `offers.rs` arms deleted. Twenty
   fresh Foundations seeds reach game over with zero card-specific code.
3. **Swap, pending, and viewer-safety gates hold:** done-when 2, 3, and 4 in
   `scratch/plan.md`, with blanked-span controls.
4. **Stacking and `pool` nodes:** stacked Scene matches its unstacked expansion
   in logits and value; `known_hand`, `known_library`, and open-decklist `pool`
   nodes replace `PlayerFact`; checkpoint save/reopen/rebind passes.
5. **CUDA SMALL smoke, L4 timing, and v11 head-to-head:** 10-update SMALL TLA
   smoke runs on rented CUDA within the USD 50 Task cap, matched L4 timings
   (with live-token BF16) are recorded against v11, and Scene plays v11 head to
   head on paired TLA deals through the real evaluation child.
