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
  battlefield stats when in play, `rank`, `count: f32`, `certainty: f32`).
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
| `answers` | `to` / `literal` fills `span` of `from`'s text (committed when `offered = None`, legal offer when `offered = Some(action_index)`) | `Target`, `Selected`, `Paid`, `Candidate`, `Ordered`, `Inspected`, `Watches`, `Remembers`, `Holds`, `AssignedDamage`, `MayCast`, `TriggeredBy`, `RemainingTarget`, `InheritedTarget`, `TappedFor*`, `DiscardedForCost`, `BeheldForCost`, `ReservedSacrifice`, … (~30 roles) |
| `source` | an `Effect` (or copy/grant) came from this `Object` / `Effect` | `Source`, `GrantedBy`, `CopiedFrom`, `PreparedBy` |
| `affects` | a continuous/sustained effect applies to this target | `Affects`, `Sustains` |
| `attached` | Aura, Equipment, Fortification | `AttachedTo` |
| `attacks` | combat attacker → defender | `Attacks` |
| `blocks` | combat blocker → attacker | `Blocks` |

There is no `Prompt` node, no `PromptKind` enum, and no `OfferRole` enum in
Scene.

### 2. Exhaustive `DecisionView` shared with Academy

`Action::ChooseMode` serves 15 different decisions and `Action::SelectCard`
serves a dozen more, so an offer's meaning cannot be recovered from `Action`
alone. Instead, one compile-time exhaustive engine projection
(`managym/src/flow/decision_view.rs` or similar), keyed on `(decision, action)`,
emits:

- **The ask:** `(holder, span, remaining)` — pointing to the active blank inside
  the holder's text (printed/selected text on the `Object`/`Effect`, a rulebook
  entry on `Turn`, or a short live runtime text attached to the holder for
  runtime-modified costs/budgets like `ManaSpend`, `ResolutionPayment`,
  `TapCost`, `AssignCombatDamage`, `DivideAmount`).
- **Committed context answers:** `answers` edges for already-chosen targets,
  paid costs, drafts, inspected cards, and pile members.
- **Legal offers (1-to-1 with `ActionSpace.actions`):** each native action
  becomes an `offered` `answers` edge `(from = holder, span, to, literal,
  offered = Some(action_index))`.
  - Unfocused offers (`Pass`, `Decline`, `X = k`, `NameCard`, `ManaSpend` unit)
    use `to = holder` (self-edge) so they pass through the exact same message
    kernel and reach the holder and value head.
  - Multi-card offers (`ChoosePile`) point to a lightweight `Effect` pile node
    whose cards connect to it via `answers` edges.
- **Academy widget hints (optional metadata):** `DecisionView` can carry coarse
  widget hints (`archetype`, `verb`, English rendering) for Academy; whether the
  model reads them is an ablation, not baked into the schema.

This moves the ~49 decision sites into **one** compile-time exhaustive place
shared with Academy, deleting the duplicate per-decision reverse-engineering in
`scene/offers.rs` and `scene/replacements.rs`.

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

### 4. Stacking, `count` + `certainty`, and `pool` nodes (belief experiment deferred)

Every node carries `count: f32` (expected multiplicity) and `certainty: f32`
($P(\ge 1 \text{ copy})$):

- **Stacking (`×N`):** identical viewer-indistinguishable objects collapse to
  one node with `count = N, certainty = 1.0`. Attention adds `+ log(count)` to
  key logits via the mask-free augmented-key trick (compatible with jagged CUDA
  SDPA); edge messages and pooled readouts weight by `count`. Stacked scenes
  must match unstacked expansions in logits and value.
- **Unified zone knowledge (in MTG-609):**
  - `known_hand` and `known_library` become normal `Object` nodes (`certainty =
    1.0`, `count = k`, optional `rank`), deleting `PlayerFact`.
  - Unseen cards in open-decklist games become `pool` `Object` nodes (one per
    definition, `count = remaining unseen copies`, `certainty = 1.0`), replacing
    v11's `decklists` stream for a fair head-to-head comparison.
  - **No default hypergeometric prior hand nodes:** the flat prior is a
    deterministic function of `pool` + hand/library counts and would double
    unseen-card nodes without teaching steering. When reads exist, subtract read
    mass from `pool` (`pool -= read`).
- **Why both `count` and `certainty`:** for multi-copy reads (e.g., 8 unseen
  Islands in 32 cards with 4 in hand), $\mathbb{E}[\text{Islands}] = 1.0$ while
  $P(\text{0 Islands}) = 29.5\%$. Separating `count` from `certainty` keeps a
  certain reveal `(1.0, 1.0)` distinct from an uncertain expected-1.0 read
  `(1.0, 0.705)`.
- **Deferred to a later Task/experiment (after Scene vs. v11 on CUDA):**
  attaching MTG-659 hand/deck predictors as fractional `Hand`/`Pool` reads,
  running a **read-sensitivity check** (reveal true hand to a frozen policy and
  measure choice shifts / oracle-hand Elo) and **sampled worlds** (exact for
  joint hand correlations with zero training) **before** investing in any
  $\alpha$-curriculum / truthful-hint training for soft counterfactual steering.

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
   `DecisionView` + `Player`/`Object`/`Effect`/`Turn` + 6 edge kinds with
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
