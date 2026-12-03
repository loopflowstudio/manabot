# MTG-609: Arena-rich policy observation

Integrated plan: Neon's kickoff (`95abcf478`) revised by Astra's concept review
(`scratch/concept-review-astra.page.html`, `03f3c1f9f`). Direction is
[scratch/brief.md](brief.md). The first playable slice and its measurements are recorded below.

## Done so far

- `f6a8f200b` Sublime Epiphany (`managym/cards/src/m21.rs`) with directed casts: bounce/copy swap, one creature targeted twice, target removed in response, counter a spell and an ability. Copy-resolution fix: `CreateTokenCopy` over a target reads the departed permanent's last known form (CR 608.2h; the review confirms it, do not re-litigate).
- `51b35d764` private Scene payment slice: live pooled-mana decision → `managym._managym._scene(env)` → `manabot/scene/input.py` → `backends/torch/scene_policy.py` → native step. Offers carry spent unit and remaining cost; offer permutation preserves the chosen action; Lesson-restricted green units differ. Passed: both directed Rust tests, both Torch tests, pinned v11 pilot, public API check. One-thread CPU probe (two offers, w160, 8 heads, 1 block): 8 / 52 / 383 µs median for observation / preparation / forward. CUDA training and strength unmeasured.
- `9f1109776` concept review of the modal choice and the Scene slice (`scratch/concept-review.page.html`); dispositions below.

## Concept review 2026-12-02 (modal choice): settled

Shared modes rule, printed-order picks for spells and triggers, `chosen_modes` for single-mode spells, Azula converted (Q1a/Q2a/Q3a), viewer ordering and payment purpose: all built in 1b/1c. Still open from it: `program_vocabulary` rebinding by `(kind, value)` word, Pass 3.

## Concept review 2026-12-02 (priority, `fb2cfa013`): dispositions

`scratch/concept-review.page.html`. Modes rule, `chosen_modes` and the consuming-bullet target arrow are settled. At review time the priority prompt named nothing, so the stack item being responded to reached the decision only through learned attention.

Review's diagnostic rerun (outside the checkout, 600 steps, w64, CPU, USD 0; reuses the report's held-out printings, so diagnosis only):

| Seed | Input | Priority train | Priority held-out |
| --- | --- | ---: | ---: |
| 609 | as built | 112/224 | 40/80 |
| 609 | about = top stack item | 224/224 | 76/80 |
| 611 | as built / about | 224/224 / 224/224 | 80/80 / 80/80 |
| 612 | as built / about | 224/224 / 224/224 | 80/80 / 80/80 |
| 613 | as built / about | 224/224 / 224/224 | 76/80 / 64/80 |

Targets were 80/80 everywhere. The report's miss was an optimizer stall on seed 609, not a missing input; naming the top item ends the stall but does not make held-out uniform (613: 64/80). Focusing Pass on the top item measured the same as the prompt join (609, 611).

Findings and where they go:
1. **Priority `about` = top stack item — Pass 2a.** In the priority arm with a non-empty stack, set the prompt's existing `about` join to the item that resolves if all pass; empty stack stays `None`. No new field, word or parameter. Does not fix decisions turning on a lower item (Bumi under Opt); done-when 3 keeps varying the lower item.
2. **Report the criterion over five seeds — Pass 2a.** Every probe cell reports training, held-out and blanked accuracy per seed, so "input missing / not optimized / not generalized" separate. Re-run the binding probe as a new committed prediction on fresh held-out printings; consider more training creatures if held-out varies (eight creatures may be too few for a conjunction over card identity).
3–6. **Built in `420f5c3ec`.** Priority carries the next step or the resolving item. Scene uses viewer-safe zone rows, native per-kind columns, combat flags and separate words for rows, prompts and offer operands.

Review questions, taken as recommended (headless, reversible; flagged for ship-review):
- Q1a: attach at the prompt's `about` (passed over 1b Pass focus / 1c both: measured alike, 1a reuses the join every other prompt has).
- Q2a: done-when 2 and 3 require the criterion on every one of five seeds (passed over 4/5 or one seed: the goal is "learn reliably and not get stuck").
- Q3a: findings 5 and 6 land with the Pass 2 widening, after the probe (passed over before: finding 1 is a few lines and answers the open criterion first).

## Outcome

A second policy input, built from what a player sees on Arena, that trains and
plays beside v11:

- One row per visible thing (players, cards, permanents, pending items,
  continuous effects, one prompt) in **one shared attention stream**, linked by
  typed arrows, with **one program-token encoder and one card embedding** shared
  by printed text, runtime programs, arrows, badges and choice offers.
- Every legal offer carries the public meaning of *its own* choice; every
  target carries the instruction that will use it; every pending item reaches
  the decision at priority.
- A policy on the new input and a v11 policy train in one experiment and play
  each other on paired deals.
- v11 checkpoints keep loading unchanged through a deletable path; either
  family can be deleted whole.

## Goal (Jack Heart, 2026-12-02)

"The high-level goal is what's going to work well, learn quickly (timed, wall time), and also more importantly, learn reliably and not get stuck on the hero recipes on CUDA." Every pass is judged by that: CUDA training on the hero (TLA trophy) recipes first; other devices follow.

## Compute budget (Jack Heart, 2026-12-02)

"I think we might be at a rate limit for RunPod right now but we can use Bast or AWS machines as necessary to train this. I would say let's keep it under $50 and spend as little as possible. Do small runs, the 10 update runs initially, and only as we get further along, start to do maybe a medium run. You are approved to spend some money to get this going"

- Whole Task: at most USD 50 of rentals, spent as little as possible. Approved; no further ask needed inside that cap.
- Start with the 10-update `SMALL` preset (`manabot/recipes/tla_trophy_cohort.py`, USD 0.50 per run); move to a `MEDIUM` run (400 updates, USD 3) only once Scene trains end to end and small runs look sound.
- RunPod returned `429 rate limit exceeded for the day window` on 2026-12-02. Use Vast (configured Etude provider) or Lium when RunPod refuses; AWS has no Etude provider yet, so it would need one added first.
- Record each launch's cost once in the experiment report.

## Direction and fixed points (brief.md)

- Rebuild from scratch around the Arena view; keep what works on `main`.
- Program tokens and shared card embeddings are the core mechanism.
- As simple as possible, trading ~1% of rules completeness for learnability.
- One shared attention layer rather than many streams.
- A totally new format in parallel with v11, both in one experiment, forked at
  a high level so either deletes whole "rather than a million nested ifs".
- Must pass: the mode-to-target swap (Bumi / Sublime Epiphany shape) and every
  pending item reaching the decision at priority.
- Old policies load "for some time"; the old format is deleted eventually.

**Where the 1% line sits (adapted from the review).** Left out: interpreter
state a player never sees (frame completion kinds, caller frames, execution
holders, unread registers, raw applied-replacement ids). Kept: anything visible
on Arena that changes the right answer. The review showed the kickoff had put
four such things on the wrong side: which colors a payment spent, a pending
event's cause, combat damage already assigned, and a delayed trigger's
condition. They are back in (finding 4).

## Confirm before build (choices made here; a person should check)

Jack Heart, 2026-12-02: "Okay I think I've given enough direction. Keep it moving forward. Let's go". Items 1, 2, 4, 5 and 6 below are taken as recommended; badges-as-programs and stacked rows are taken as written (stacking built in Pass 2 if its measurement pays). MLX for Scene is deferred out of this Task: the goal is CUDA learning, and Scene evaluates on Apple machines through Torch until a separate Task ports it (MLX itself stays; on the M4 Max MLX bf16 evaluation beat MPS by 61–73% in `eval_throughput.md`). Pass 3 drops its MLX model and Torch–MLX parity.

1. **Name: `scene`, not `arena`.** *Mine, not Astra's.* `arena` already names
   the evaluation arena (`manabot/eval/models.py` `arena_key`/`arena_version`,
   "arena admission"), and `format` already names deck formats
   (`managym/src/format/`). The naming rule forbids reusing established terms.
   Proposed: the concept is a **policy input family**; the families are `v11`
   and `scene` (the scene a player sees). Modules `managym/src/scene/`,
   `manabot/scene/`, `backends/{torch,mlx}/scene_policy.py`. Alternative:
   keep `arena` as in the kickoff and the Task title, accepting two meanings.
   Reversible until a checkpoint is written in Pass 1.
2. **The family name stays private until Scene wins.** (Astra, taken.) The
   experiment recipe selects Scene through a private `SceneConfig`
   (`manabot/scene/config.py`); saved Scene checkpoints record
   `policy_input: "scene"`. The published `ObservationConfig` is untouched: no
   nullable `policy_input_version`, no new public field, no public `VectorEnv`
   method. Alternative (kickoff): a public `observation_format` literal now;
   passed over because it sets a compatibility obligation even if Scene loses
   and changes what published callers must handle.
3. **Decided (Jack Heart, 2026-12-02): implement the real Sublime Epiphany.** "I also think we should just go ahead and implement the literal cards of suimee Epiphany to test it". Define it in `managym/cards/src/m21.rs` (first printing, Core Set 2021) as an ordinary card with its directed behavior test in `managym/cards/tests/cards/m21.rs`, using existing rules types (counter target spell, counter target activated or triggered ability, return target nonland permanent, `CreateTokenCopy` of target creature you control, target player draws). The swap pair: two creatures you control, bounce one and copy the other, then exchange. Bumi stays as a composition case. Done (`f6a8f200b`). Per the concept review, Azula Always Lies (identical target requirements in both modes) carries the swap probe with Epiphany.
4. **Exact Scene re-scoring needs a packed batch or a replay, not viewer
   JSON.** (Astra, taken.) Alternative: serialize the new public evidence into
   `Observation` JSON and carry it through the Academy provider; passed over as
   a wire commitment for an experiment that may be deleted.
5. **Scene checkpoints declare what they support at admission**: self-play
   training, vector and scalar evaluation, Academy serving. Search rollout
   pools, `BeliefRows` and `recent_events` are refused with a typed error
   (frontier recipes disable the last two in both arms; decision memory is
   supported and configured identically across arms).
6. **First slice is a playable Torch decision, not the full native schema.**
   (Astra, taken; see Pass 1.) Alternative (kickoff): finalize all native
   tables, both archive paths and public config first; passed over because a
   miss in what an offer means would reopen every consumer.

## Astra's kickoff review (8 findings, all taken; detail in `03f3c1f9f`)

Offers carry resolved operands; target arrows carry the consuming instruction span, not eligibility; viewer projection precedes interning; pending items carry effective instruction, public operands and visible progress (no registers or replacement ids); programs shared by content, storage coordinates never looked up; reader chosen once at admission with explicit recovery; each acting seat encoded once in a mixed game (all four `shared_space` callers: `eval/vector.py`, `sim/sim.py`, `sim/native_game.py`, `sim/search/flat_mc.py`); prove the representation before freezing tables. Also: each relation stored once, turn/phase on the prompt row, owner and controller separate, category sizes from native enums, speed is a measurement not a promise.

## Design

The Scene graph transition uses nodes for visible occurrences and edges for
their relations, from the native viewer projection through Torch. The
implementation is in `bc898a3ea`, `c878eefd1`, `758bb5229` and `3535350a4`.
[Graph transformer research](graph-transformers.md) records the comparison
that led to messages in every trunk block. The graph branch's verification
at `257ae6ba7` covered 58 Scene tests, including batched and scalar parity,
gradients in both directions, and the standing board links, plus 97 Rust
observability tests and the public API check.

The merge at `01721f141` passed 83 Scene tests, the pinned v11 replay, one
engine Scene test and the public API check with the rebuilt debug extension.

### Families and the fork

- A family owns space, native encoder, host preparation, model, checkpoint
  writer and resume. A persisted record is decoded **once** at admission:
  `policy_input: "scene"` selects Scene; `policy_input_version: 11` with no
  family key selects v11; a record with neither keeps today's v1 rejection;
  contradictory or unknown identifiers raise before any array is bound.
  Cross-family warm start is refused by name.
- v11 keeps its public config, `Prepared` identity, wire bytes, architecture
  hash, readings, vocabulary and weights byte for byte.
- Fork per layer, one dispatch point each, no family conditionals inside
  encoders or models:

| Layer | Shared, in neither deletion list | v11 | Scene |
| --- | --- | --- | --- |
| Engine | rules, viewer visibility authorities, `cards/tokens.rs`, printed program catalog, `ObservationBatch` container, `VectorEnv` stepping | `agent/observation_{layout,encoder}.rs`, `policy_input/` | `managym/src/scene/` |
| Python | checkpoint container I/O, catalog rebinding, `Prepared` | `policy/prepare.py`, `policy/readings.py` | `manabot/scene/` |
| Backends | attention blocks, `LiveTokens`/`CompactAttention`, packed GRU, `NameCandidateEncoder`, `DecisionMemory`, readouts, learner loops | `torch/{policy,facts,continuation,shared_effects}.py`, `mlx/policy.py` | `{torch,mlx}/scene_policy.py` |

- `Observation`'s viewer projections (`ContinuationFrame`, `effect_execution`)
  feed Academy, LLM text and heuristics independently of v11 weights, so they
  are **not** in the v11 removal set. Retiring v11 keeps the typed
  last-supported-release error for old artifacts.
- Shared-catalog embeddings and one attention stream are fixed at the Scene
  family boundary; no v11 `ModelConfig` knob can switch them off.

### Nodes (one attention sequence)

Typed native columns in separate buffers, one learned sequence. Columns below
are starting points; Pass 1 decides them against real decisions.

- **players** (2): life, zone counts, mana pool, turn counters, status flags,
  knowledge streams (`known_hand`, `known_library`, `decklists`).
- **cards**: visible cards outside battlefield and stack; zone, definition,
  characteristics, play permissions. A known printing, a hidden card and a
  visible object are three cases; a hidden card has no definition join.
- **permanents**: effective (layered) characteristics of the face this viewer
  sees; **owner and controller separately**; tapped, combat, damage,
  counters summary. A face-down permanent is a targetable node with no printing.
- **pending**: one node per visible occurrence: stack items, announcements in
  flight, the resolving item, waiting triggers, delayed triggers, scheduled
  turns/combats. Each has `text_ref` (the program it will run), controller,
  snapshotted numbers, the **public colors spent** on it (exact contributions
  where an effect reads them), and for a delayed trigger its **event predicate,
  frequency and expiry** as text plus a `Watches` edge to the one object
  incarnation it follows. A scheduled combat carries its restriction text
  ("only land creatures can attack"). Opening-hand state belongs to the player
  and prompt nodes.
- **effects**: continuous effects with their own duration or several affected
  objects; modification text plus `Affects` edges.
- **prompt** (always 1): decision kind (exhaustive over `Decision`,
  `PendingChoice`, `ActionSpaceKind`), turn/phase/step, the active instruction,
  the **remaining cost as a structured program** (hybrid pips keep their
  pairing: `{W/U}{B/R}` and `{W/B}{U/R}` differ), the interrupted cost when a
  mana ability asks its own question, the **completion that resumes** (Scried
  versus Surveilled), and for a replacement order the proposed event's kind,
  amount and **cause**.

### Stacked nodes (×N)

Like Arena's "×5" token piles, rows that are indistinguishable to the viewer collapse into one row with a multiplicity `count`. Two rows are indistinguishable when their typed columns, installed badge programs and every arrow in and out are equal (a native content key computed after viewer projection). This covers identical untapped tokens, identical waiting or stacked triggers with no distinguishing target, source or "that creature", and an opponent's hidden hand cards.

Collapsing is exact for attention: N equal keys with logit l receive the same total weight as one key with logit l + log N, and the N equal queries produce identical outputs. So each attention layer adds log(count) to the logit of a stacked key, and every pooled readout (value head, means) weights a stacked row by its count. Offers that differ only in which copy they name share one score with + log(count), and the native action is any copy's index. A grouped decision over copies (attack with k of 5 tokens) offers counts, not subsets. Rows split as soon as anything distinguishes them (one attacks, one gets a counter, triggers choose different targets).

Pass 2 measures how much stacking shortens real TLA sequences (p50/p95 rows with and without it); stacking is built in Pass 2 if it pays. Confirm before build.

### Equivalence classes are engine infrastructure

Stacking reads managym's existing equivalence module, `managym/src/flow/interchangeable.rs` (fail-closed rules interchangeability; already folds action spaces with `fold_action_space`, `partition_interchangeable_permanents`, `deduplicate_interchangeable_targets`, and serves mana payment). Scene adds one coarser layer on top, viewer indistinguishability (rules-interchangeable public objects, plus hidden objects this viewer cannot tell apart), exposed natively as classes so Scene stacking, Academy's "×N" display and the policy's offer sharing use the same answer. The duplicate predicate in `agent/heuristic/combat.rs::interchangeable` moves onto the shared module. No second equivalence definition in Python or the browser.

### Sequence-length budget

Per layer, attention costs about 2·n²·d and the projections plus feed-forward about 20·n·d² (feed-forward width 8d), so the quadratic term only dominates past n ≈ 10·d (≈1,600 rows at d = 160). For expected boards the cost of more rows is mostly linear. Levers, in order:
1. Stacked nodes (above).
2. Use nodes for things a player can see or act on. Hidden library and unseen deck contents stay counts and `decklists` knowledge.
3. Attention runs over nodes. Badges add to their hosts, and each block exchanges messages along edges. The offer scorer reads the trunk's output.
4. Live-token jagged attention is the CUDA training layout. Measured: on an L4 learner step it was 1.45× (w160l8) and 1.91× (w384l8) faster than bucketed shapes (`experiments/reports/live_token_attention.md`); it was slower for ~9-row served evaluation (15%, `eval_forward_layout.md`) and CPU collection (1.7–1.9×), and has no BF16 training run (`bf16_behavior_logs.md`). Jack Heart: "large CUDA batches, to be fair, are the biggest thing so that makes me actually pretty positive on it." Scene supports it from the start on CUDA training; Pass 4 verifies it on Scene's own sequences in BF16, and small-batch evaluation keeps the padded/bucketed forward.
5. If Pass 2 shows large peripheral zones (graveyards, exile), give them a cheaper path: they read the main stream through cross-attention in fewer layers and are summarised back, instead of full self-attention in every layer. Decided from measurements, not now.
6. Content-interned program encodings cached across a batch and across inference steps.
Pass 2 reports p50/p95/max rows per row kind on TLA and Foundations, with and without stacking; Pass 4 times both families on L4.

### Edges (one record per relation)

`from`, `to` (node or, when the object departed, a definition), `role`,
`amount`, `legal`, `text_ref`, `operand`.

- The prompt points to its subject with `About`. Attached permanents point
  to their hosts with `AttachedTo`, and a permanent holding a visible card
  in exile uses `Holds`. `Sustains` links a live source to the permanent its
  effect acts on. Each uses the engine's exact object appearances.

- A target edge's `text_ref` is the **mode/instruction span that consumes the
  target** from the effective chosen program, and `operand` is the target's
  local position inside that span. No global ordinal.
- Roles derive from native enums. They include attached/blocking/attacking
  (attacker → defender player or permanent; a creature stays blocked after its
  blocker leaves), source, targets, watches, affects, copies (to the copied
  **definition**, exceptions as text), the prompt's `about`/selected/ordered
  top and bottom, and **damage already assigned** to each earlier recipient
  during combat assignment.
- Bolt Bend over two activations of one Invoker targets an activation node.
- Suspended work follows live public dependencies within node capacity and
  raises a capacity error on overflow; there is no nesting cap.

### Badges are programs

Jack Heart asked: "why aren't the fax rows/badges here basically just yet more programming coatings?" Decision: a badge is a short program in the shared program-token vocabulary, attached to a row (or an arrow), read by the same `ProgramEncoder`. Counters, added/chosen subtypes and colors, non-evergreen keywords, names, used abilities, ward price, pooled-mana riders, protection and copy exceptions are all programs; counts and amounts are number tokens read continuously. The encoder pools sequences of at most two tokens as an embedding sum (no GRU step) and runs the GRU only on longer ones, so the common case costs one lookup. There is no badge-kind enum, no badge projection and no deduplication rule. Rows keep typed columns only for universal engine state (life, tapped, power/toughness, zone, owner/controller). Programs stay in player-facing words and object joins, never storage coordinates or interpreter field labels. Confirm before build (alternative: flat badges without the program vocabulary).

Badges have no rows. A badge with exactly one host and no other participant is encoded and summed into its host's row before attention (sum keeps multiplicity). Anything with several affected objects, a source that matters, or its own lifetime is an `effects` row with `affects` arrows instead. Pass 2 checks for a single-host case where pairing between two badges carries meaning beyond the host's typed columns.

### Program text

- One `ProgramEncoder` (token embedding, continuous integer reading, one
  packed GRU) for printed definitions, printed slices and runtime programs.
- **Content-interned**: equal viewer-safe token sequences get one embedding
  whether they came from the pack or the observation. A copied Soul Tether or
  a modified activation owns the program it will execute; Omen, Adventure and
  back-face offers use the face they cast, and a lookup miss is an error, never
  a fall back to the front face. A chosen empty modal program differs from
  absent text.
- Genuine numbers read continuously; categorical words are embeddings; game
  objects are joins; a reference to another card binds by **definition key**
  to the shared definition embedding. `TokenKind::DefinitionRef` holds a
  pack-local row and never reaches a lookup or numeric projection as that row.
- An archive binds a positive slice index to the writer's content (or verifies
  the exact catalog mapping) on reopen.

### Offers

One row per native offer, in native order, with the native action index kept
beside it for execution and never as a feature. Each row carries the
legal-action producer's **resolved values**, tokenized from the same structures
the labels in `flow/action.rs` read (never from the English): the mana unit
spent and the cost that remains, the chosen mode's instruction, a color or
creature-type name, the pile side with visible membership and the hidden
pile's public size, a damage amount, a name group's bounds. Objects are focus
joins; amounts are numbers. Offers are scored after attention against the
prompt row and their focus rows, so they add no attention cost. Offers whose
consequences are identical to this viewer may share a score.

### Model

Program encoder → typed node projections plus definition and text embeddings
→ badge scatter → shared trunk → offer scorer and value head. Each trunk
block runs pre-norm attention with QK RMS normalization, exchanges
instruction-conditioned messages in both directions along the edges, then
runs its feedforward layer. Node counts are one until stacking is measured.
The messages read the current state of both endpoints, so a later block can
carry a target's board context back to the spell and the prompt. The message
output projections start at zero. Pairwise attention bias, encoder choice
and depth stay empirical.

### Viewer safety

Consult the seat-specific zone, reveal, last-known and decklist authorities
before allocating anything. The chooser under player control gets that
player's in-game information and no outside-game access.
`Decision::library_inspection` names the owner and inspected set;
`revealed_objects` gives an opponent choosing a pile only its face-up cards.
Counts of distinct private programs and orders derived from hidden ids are
leaks. During private targeting or scry the other seat sees the public pending
item without private operands.

### Games with two families

- One native game; the family is chosen at decision time for the acting seat.
  Single-family vectors keep the fused step-and-encode path. A mixed game steps
  once, learns the next acting seat, groups live slots by required layout and
  encodes each slot **once**.
- Game settings that `shared_space` checks today (action limit, overflow
  handling, include-own memory) are matched across arms and chosen at setup;
  native offer order and truncation evidence are kept per seat; viewer memory
  is captured from game start and each policy reads its configured history.
- All four `shared_space` callers change or refuse: vector evaluation, scalar
  `sim`, the native game child, and search (refused, confirm item 5).
- Scene rows are built from the live viewer-safe position at the policy's
  boundary, for scalar and vector routes alike; nothing is added to
  `Observation::new`.

## Done when

1. **Offers.** In `flow/mana/tests/manual_payment/coupled_boards.rs` (cost {1},
   pool red+green) the two spend offers have different rows; likewise two units
   of one color with different spending restrictions, and the two `ChoosePile`
   offers. Permuting offers permutes scores and the selected native action is
   unchanged.
2. **Mode-to-target swap** (Azula and Epiphany). On a legal pair where both creatures qualify for
   both modes and only the bindings are exchanged: each target's node differs
   after edge exchange by the instruction it receives. With distinguishable
   creatures the spell's node differs too. Blanking the edge instruction
   makes the exchanged bindings equivalent. Bumi (including zero modes)
   passes as a composition case. The pre-graph supervised comparisons fell
   short of the 95% criterion across seeds on held-out boards and printings.
   The graph branch verifies the binding and its gradient. The learning
   comparison belongs to the self-play experiment in Pass 4.
3. **Pending at priority.** With a real choice between pass and another
   action, and two pending items present, varying one visible occurrence (a
   delayed trigger's body, its predicate alone, a prepared-spell copy's
   program, an inline trigger, a spell's target) changes the prompt/target
   representation, relative legal logits and value at fixed weights, with a
   nonzero gradient along that occurrence's own path. Blanked pending text is
   the control. Firing or expiring the watcher leaves the right item.
4. **Viewer pairs.** Two legal states with equal public history, choices and
   counts but different unseen printings (face-down pile, closed hand/library,
   face-down exile) give the uninformed seat an identical complete input (text
   payload, row order, memory, action alignment); the entitled seat, and
   everyone after a reveal, sees a difference. Swapping equal public copies or
   renumbering internal objects changes nothing.
5. **Decision coverage.** Each of the six `effect-execution-v8` pairs, built
   from the live Rust fixture, differs in the named row or edge the decision
   uses (selected object, remaining target, completion event, counter cause,
   token count, departed source power), not merely somewhere in a blob. Plus:
   prevent-then-double versus double-then-prevent (4 versus 5 damage) through
   resolution; a multi-block assignment advanced through damage with blockers
   permuted; hybrid pairing; Uncle's Musings payments of equal total and
   different colors; prepared Soul Tether + Codie copy; Omen/Adventure/back
   face; Bolt Bend over two Invokers; Earth Rumble.
6. **Text identity.** Printed and inline encodings of the same content embed
   identically; reordered definitions, a newly added card and an unseen
   categorical word behave as the admission rule declares.
7. **Families.** A pre-change v11 checkpoint and archive open, resume,
   reproduce the pinned pilot (after the declared modes break) and serve through Academy. A Scene
   checkpoint saves, reopens and scores the same packed
   row after leaving the process. (MLX Scene model and parity deferred out of this Task.)
8. **Head to head.** Scene plays v11 on paired TLA deals in both seatings
   through the real evaluation child; scalar and mixed vector scores agree for
   the same seat and native decision; the recorded action maps back to that
   decision; a live Academy choice goes through the provider.
9. **Measured cost.** Encode, preparation, forward/backward and whole-update
   time against v11 on CUDA (L4) under one workload, precision and
   optimization setting, with p50/p95 live rows and text lengths, cache
   behavior and overflow counts on the frontier recipe's capacities (128 cards
   per player, 64 offers). No target ratio is promised and no default changes
   from a speed probe or supervised label.
10. `scripts/public_api.py check`, package boundaries, release and report
    helper tests pass; the deletion list for each family is written down.

## Passes

1. **One playable decision, Torch only, private.** Payment slice done (`51b35d764`).
   - **1b built in `fd9744466` and `570e8ca15`.** Printed-order picks bind targets through resolution and preserve the heuristic’s two Azula targets. Epiphany’s five clauses use 206 tokens (was 2,892), Azula uses 83 (was 138), all other printed programs match, and the catalog maximum is 617.
   - `6863c5fff` refreshed four Academy demos and five navigation positions. The pinned v11 deal reproduced all 109 decisions and every probability exactly. M21 (11), TLA (495), CR 603 (13), the Craftwork Crusher, heuristic, v16, semantic, Scene and v11 catalog checks passed in debug. The release Engine Budget digest comparison belongs to hosted CI.
   - **1c built in `2172fa754`.** Native rows, a prompt and role-tagged offers feed Torch directly. Azula and Epiphany pass the pre-attention target swap and blanked-instruction control, Bumi’s lower trigger changes counter/pass odds and value beneath Opt, and the chooser’s entire input matches across two hidden deals until reveal. Six focused tests and the public API check passed. On a constructed 29-row Epiphany priority decision (two arrows, two offers, 239 packed words), one CPU thread at width 160 and eight heads took median 614 / 916 / 3,984 µs for native projection / host preparation / forward over 30 calls after five warmups.
2. **Every decision.** First held-out probe (`170b26ada`, `experiments/reports/scene_mode_binding.md`): targets 40/40, priority 20/40 per spell on seed 609, blanked 20/40. Review `fb2cfa013` traced it to an optimizer stall (above).
   - **2a built in `f1161ecb0`.** Priority names the top stack item. On five fresh held-out printings, all seeds scored 40/40 on targets and 20/40 blanked for both decisions. Only 609 and 611 cleared every priority cell. Seeds 612 and 613 fit training but missed on unseen printings, and 614 remained at chance on Azula priority even in training. Done-when 2 stays open. See `experiments/reports/scene_mode_binding.md`.
   - **2b board and combat built in `420f5c3ec`.** Both combat declarations reach Torch and execute. Eleven focused Scene tests cover first strike, vigilance, visible and hidden zones, native actions, payment and mode bindings. The two turn-schedule tests, pinned v11 game and public API check passed. A constructed 49-row priority board (32 permanents, two offers, 23 packed words) at width 160 and eight heads took 14 / 375 / 1,268 µs median for projection / preparation / forward over 30 calls after five warmups on one CPU thread.
   - **2b delayed triggers built in `9f29d9ca6`.** Jace and Garruk's predicates and bodies each changed the priority prompt, Counterspell/pass logit difference and value on all five fixed-weight seeds. With source printings masked, blanking both erased the difference. Searing Blood fired or expired while the earthbent land's watcher persisted. All 17 focused Scene cases and the public API check passed. A 31-row priority board with both watchers, two offers and 147 packed words took 45 / 636 / 2,035 µs median for projection / preparation / forward at width 160 and eight heads (one CPU thread, 30 calls after five warmups).
   - **2b prepared spells built in `25afb7aea`.** Soul Tether names its preparer, both copies resolve, and Vicious Verse binds its target while announced. Across all five fixed-weight seeds, swapping Soul Tether for Peer Review beneath Opt changed the opponent’s Counterspell/pass logit difference, prompt and value. Masking the source printing and blanking the copy’s text gave identical outputs with both programs present in both branches. Fourteen focused Scene cases, the native Codie fixture and the public API check passed. A 40-row priority board with two preparations and three offers took 31 / 417 / 1,284 µs median for projection / preparation / forward (one CPU thread, width 160, eight heads, 30 calls after five warmups).
   - **2b alternate faces built in `ffd41b3b5`.** All three Regent cascade choices resolved as offered. Paid Exude Toxin carried X=2, Spew Flame bound its target and returned Smaug as a cast offer, Photon’s embedding changed its score against Monica despite equal spell text, and Tidal Haven entered as the offered land. Sixteen focused Scene tests, the native cascade fixture and the public API check passed. A 49-row cascade choice with three offers and 93 packed words took 47 / 751 / 2,347 µs median for projection / preparation / forward (one CPU thread, width 160, eight heads, 30 calls after five warmups).
   - **2b damage and counter replacements built in `d98f9daf3`.** The CR 616 Bolt fixture committed four or five damage by named order. Torch distinguished the printed Firepower/Tyrant offers with equal focus and their native actions dealt eight or seven. A resolved shield, departed damage source, two simultaneous recipients and a counter placement modified twice passed the five Scene checks. The public API check passed. The 18-row Bolt decision (two offers, 103 packed words) took 54 / 702 / 2,063 µs median for projection / preparation / forward on one CPU thread (width 160, eight heads, 30 calls after five warmups).
   - **2b zone moves, token creation and life gain built in `2bc6979b9`.** Either Militant exiled the discarded Bolt, one or two proposed Rats became four or eight tapped Rats, Electroduplicate made four hasty copies, and both Angels modified the Hawk and Nighthawk gains before life totals changed from 24–20 to 31–17. Eleven Scene replacement checks, the native Angel fixture, pinned v11 game and public API check passed. The 17-row copy decision (two offers, 78 packed words) took 37 / 532 / 1,685 µs median for projection / preparation / forward on one CPU thread at width 160 and eight heads (30 calls after five warmups).
   - **Program encoder built in `3ee39f2e5`.** Native instruction spans, shared printed and runtime text, whole-card dropout and a batched eight-layer trunk reached the frozen three-seed comparison. Baseline priority stayed at 20/40 for both spells on every seed. The contextual GRU reached 40/40 in all four cells only on seed 612. No variant earned a default change. Done-when 2 stays open; see `experiments/reports/scene_mode_binding.md` at `e8cabc41a` for the 21 runs and the width-384 batching measurement.
   - **2b effect execution built in `573bb35b4`.** All six live `effect-execution-v8` pairs reached the named Scene operand and executed. Torch scored both Uncharted Voyage placements and returned the Ogre to the advertised library rank. Two Rust tests, six Python cases and the public API check passed. The 17-row Voyage choice (four arrows, two offers, 224 packed words) took 124 / 1,041 / 6,056 µs median for projection / preparation / forward with the default width-160 eight-block transformer on one CPU thread (30 calls after five warmups, shared machine).
   - **2b combat damage built in `7723b3708`.** Regrower dealt all five splits in both blocker orders. Torch distinguished swapped earlier amounts before attention and executed the same remaining choice. The two-trampler split, pinned v11 game and public API check passed. With 16 blockers and 12 earlier choices (27 rows, 46 arrows, five offers, 301 packed words), projection / preparation / forward took 2,973 / 846 / 9,625 µs median on one CPU thread (width 160, eight blocks, 30 calls after five warmups).
   - **2b opening hands built in `48e7e595d`.** Both seats mulliganed twice, bottomed cards deepest first, made optional pregame entries and reached first-turn priority. Swapping two bottomed printings changed the chooser's representation and preserved the opponent's complete prepared input. CR 103, the Torch opening test, the pinned v11 game and public API check passed. A seed-609 TLA opening (17 rows, two offers, 542 packed words) took 39 / 1,426 / 35,255 µs median for projection / preparation / forward on one CPU thread (width 160, eight blocks, 30 calls after five warmups).
   - **2b permanent activations built in `0a67b0e0a`.** The Clue offer shared its printed program, paid {2} and sacrificed the token before drawing on resolution. Fishing Pole’s granted activation named and tapped both permanents.
   - **2b library searches built in `848b39ade`.** Bushwhack found Forest, found Mountain or declined, clearing a known bottom card on all three branches. Springbloom Druid finished after one selection and put it onto the battlefield tapped. The native Fortune Teller regression, four new Scene tests, Voyage resolution, pinned v11 game and public API check passed.
   - **2b activated targets and linked exile built in `269197449`.** Kaito’s +1 made either chosen creature unblockable, or neither on decline, then drew and discarded. Azula’s opponent chose both exiles and her controller cast Gray Ogre without red mana; removing Azula ended both permissions. Hama could decline. The native Azula test, eight Python checks (including the pinned v11 replay) and the public API check passed.
   - **2b optional payments built in `aaf9b0f81`.** Burst Lightning's kicker offers price both casts and the spell keeps `kicked`; resolution payments (Fire Nation Drill tap, ward life, waterbend) carry each branch's instructions; crew/saddle prompts and tapped-for-power arrows. Seed-609 walk (first two playable train pools, native-v4 both seats): TLA finished its game in 193 choices; Foundations advanced 103 → 148.
   - **2b private inspection and library ordering built in `1be1bbd89`.** Squad Rallier takes or declines, Loot carries its resolved mana value bound and puts the choice onto the battlefield, and Accumulate Wisdom commits either bottom order. Three new Python tests, six focused regression tests including the pinned v11 game, and the public API check passed with the debug extension. Seed 609 Foundations advanced from 148 to 225 choices. TLA finished in 193 again.
   - **2b trigger ordering built in `f46fcbf44`.** Both Ashroot Animists placed first, bound targets and resolved with their own power. Five focused Python tests on the debug extension and the public API check passed. Seed 609 Foundations advanced from 225 choices to game over at 274, and TLA ended at 193. The Foundations ordering prompt (57 rows, 2 offers) took 1,518 / 3,752 / 61,940 µs median for projection / preparation / forward (one CPU thread, default width 160 and eight blocks, 30 calls after five warmups).
   - **2b hand activations and card selections built in `83093da9a`.** Canyon Crawler paid and found or declined a Swamp, and Yuyan Archers discarded either offered card and drew or declined. Eight focused tests (including the pinned v11 game) and the public API check passed. TLA seeds 610–613 advanced from 6, 10, 9 and 8 choices to 21, 194, 131 and 30, respectively.
   - **2b announced payment taps built in `f57b06d40`.** Invasion Submersible and Hama's exiled Lightning Strike resolved after waterbend payments. A white convoke creature paid either offered pip and left the corresponding balance. One focused Rust test, 11 Python tests including the pinned v11 replay, and the public API check passed. TLA seeds 610–612 advanced from 21 / 194 / 131 choices to game over at 174 / 249 / 258. Seed 613 advanced from 30 to 36. A constructed Submersible payment with 23 rows and 14 offers took 893 µs median for native Scene projection in the dev build (30 calls after five warmups).
   - **2b announced sacrifice or mana built in `0fc8edcbb`.** Deadly Precision offered both sacrifice candidates for {B}, or {4}{B} alone. All three offers resolved; both sacrifices stayed reserved until the payment completed. After the Scene graph merge, TLA seed 613 advanced from 36 choices to game over at 272.
   - **2b surveil built in `a9753ed14`.** Both Wary Thespian offers resolved, and Cephalid Inkmage ordered the two kept cards after the graveyard move. Foundations seed 613 advanced from choice 8 to game over at 131. Five focused Python checks, including the pinned v11 replay, one native card test and the public API check passed. Earlier projection-only Foundations seeds 610–612 ended at 62, 213 and 139.
   - **2b trigger event context built in `1257d9d36`.** Waiting, placing and stacked triggers retain their viewer-safe event links, including public departed subjects. Renumbering the native trigger IDs and supplying an unavailable subject each left the complete Scene equal. Seven Rust tests, four Python tests including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks remain deferred.
   - **2b retargeting built in `88db33dd4`.** Torch scored both Wildheart Invoker activations, and Bolt Bend changed only the chosen occurrence. An Arc Trail copy held its draft until commit, and a Lightning Bolt copy retained its face after the original was countered. One Rust test, eight Python checks including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks remain deferred.
   - **2b divided targets built in `925451b76`.** Both Biogenic Upgrade splits reached Torch and resolved on the intended original and copied targets after retargeting. Blanking amounts erased the difference between the stacked positions. Rolling Thunder and Chandra resolved their divided damage. One Rust test, ten Python checks on the rebuilt extension including the pinned v11 replay, seven combat and graph regressions, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b counter distribution built in `3f99513a1`.** Crashing Wave scored exactly three eligible recipients at each choice and placed two stun counters on Hill Giant and one on Llanowar Elves. Two Rust tests, eight Python checks including the pinned v11 replay, and the public API check passed. On the 21-node board (four edges, three offers), one CPU thread at width 160 and eight blocks took 98 / 463 / 4,051 µs median for projection / preparation / forward (30 calls after five warmups). Full Rust and CUDA checks remain deferred.
   - **2b scry built in `2d84e3e05`.** Torch scored Gather the White Lotus’s four placements and both drafts committed in draw order. Bumi’s opponent saw their own two-card bottom draft before the third pick. One Rust test, ten Python checks including the pinned v11 replay, and the public API check passed. Six seeded native-v4 TLA and Foundations games (614–616 each) reached game over through Scene projection. Full Rust and CUDA checks are deferred.
   - **2b Learn built in `61eac54f3`.** Torch scored and executed both discards, both Lesson retrievals and decline. Secret of Bloodbending produced identical model input across two closed sideboards, and a retrieved Lesson appeared to the opponent as a public hand count. Two native card fixtures, six Python tests including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b resolving permanent choices built in `e8abaf1c2`.** Torch scored both Perforating Artist sacrifices and decline, and each branch resolved as offered. The native card fixture, four Python tests including the pinned v11 replay, and the public API check passed. Five Foundations train-pool games reached game over through native Scene projection, with four permanent choices across seeds 804 and 805. The first such prompt at seed 804 (33 nodes, six edges, two offers) took 431 / 2,350 / 22,189 µs median for projection / preparation / forward on one CPU thread at width 160 and eight blocks (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b mana production choices built in `882ae941e`.** Torch scored all five restricted White Lotus Hideout colors, each added the offered mana, and the filtered green-only offer paid for Seismic Sense. Heartbeat of Spring linked the tapped land and resumed both an announced spell and a mana activation fee. Three Rust tests, five Python tests including the pinned v11 replay, and the public API check passed. On the directed 28-node board with five offers, one CPU thread at width 160 and eight blocks took 518 / 3,271 / 45,332 µs median for projection / preparation / forward (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b mana activation fees built in `db74e0958`.** Torch scored White Lotus Hideout's direct payment and Island-tap paths through unrestricted output, with blue left only after the extra tap. Supportive Parents showed the count of creatures still needed and tapped the selected Ogre and Elves. Twenty-three Rust tests, eight Python tests including the pinned v11 replay, and the public API check passed. A 30-node fee prompt with seven offers took 187 / 1,189 / 10,144 µs median for projection / preparation / forward on one CPU thread at width 160 and eight blocks (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b optional payment X built in `104c3d06e`.** Torch scored X=0, 1, 2 and decline. Payment left the chosen X on the reflexive trigger and produced the matching counters and tapped forests. Decline skipped the trigger. Two Rust card tests, four Python checks including the pinned v11 replay, and the public API check passed. On the 18-node prompt with four offers, one CPU thread at width 160 and eight blocks took 101 / 547 / 3,408 µs median for projection / preparation / forward (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b revealed-hand discard built in `babfcd0fb`.** Dai Li Indoctrination's four hand printings became known on resolution. Torch scored the two eligible creatures and each branch discarded only the one chosen. The native card test, four Python tests including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b legend rule built in `e2bc8a6ba`.** Torch scored both Suki and both Gran-Gran offers. The second chooser saw which Suki would stay, and all four combinations committed the chosen survivors and moved the other two to their owners' graveyards. One Rust test, four Python tests including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b enter-as-copy built in `970e8258b`.** Torch scored and executed both creature offers and decline for Clone and Altered Ego. The Villager copy entered tapped, the Ogre copy entered untapped, paid X added two counters, and each declined spell died as itself. Three Rust tests, seven focused Python tests including the pinned v11 game, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b entering attackers built in `9b033d1c8`.** Torch scored the Ally Token's two defenders, and Scene linked the entered token to the chosen one. The branches left the player and Kaito at 17 life and three loyalty or 18 life and two loyalty. One Rust test, five Python tests including both copy-entry regressions and the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b entry values built in `85650d804`.** Torch scored Haven's five colors, Automaton's six groups and all 61 types in Construct–Gnoll, and the Jarkeld opponent offer. The Haven branches produced blue or green mana. Elf raised Llanowar Elves to two power and Construct left it at one. Eight focused Python checks including the pinned v11 replay and the public API check passed. The 15-node Automaton prompt (three edges, 61 offers) took 157 / 1,561 / 8,656 µs median for projection / preparation / forward on one CPU thread at width 160 and eight blocks (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b simultaneous entry order built in `16e605ce4`.** Torch scored both Voice of All orders equally, and the two exact copies acquired their own protections and entered together. The native Voice regression, ten focused Python checks including the pinned v11 replay, and the public API check passed. The 23-node order prompt (two edges, two offers) took 235 / 1,312 / 9,074 µs median for projection / preparation / forward on one CPU thread at width 160 and eight blocks (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b card naming and retained entry answers built in `150716a65`.** Torch scored Spyglass's native groups and leaves in both entry orders, and its inspection began at its own prompt. Giant Koi lost its activation only when named. Soul Tether's name survived into Banner's prompt, each Voice copy retained its own color, and Dispossess searched and exiled an offered Sol Ring. Three Rust and 11 Python checks, including the pinned v11 replay, and the public API check passed. The 22-node Spyglass leaf (six edges, 62 offers) took 292 / 1,568 / 11,217 µs median for projection / preparation / forward on one CPU thread at width 160 and eight blocks (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b distinct-name searches and revealed splits built in `60ef71645`.** Torch scored Elemental Teachings' search and both split prompts. Picked names left the offers, unrevealed copies stayed private, and the opponent saw their first pick in the graveyard before sending a second there. The other two entered tapped. Finishing after one search pick offered only that land for the graveyard, and Three Dreams put its selected Aura into hand. One Rust test, eight Python checks including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b Manifest Dread built in `a6e3c81db`.** Torch scored both private offers, each produced a face-down 2/2 and put the other card in the graveyard, and changing the concealed printing preserved the opponent's full Scene. Three native fixtures, six Python checks including the pinned v11 replay and Teachings and Three Dreams regressions, and the public API check passed. On a 37-node prompt (four edges, two offers), one CPU thread at width 160 and eight blocks took 759 / 966 / 6,672 µs median for projection / preparation / scoring (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b turning a manifest face up built in `442aa9cbf`.** Torch scored the native `{1}{G}` offer and both spend choices. The payment stayed linked to the same creature, its printing became public before spending, and either spend preserved its counters and object identity. All 15 Duskmourn fixtures, eight Python checks including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b Foretell built in `69e659780`.** Torch scored both {2} offers and both initial spends. The opponent's complete prepared Scene matched across concealed printings for either spend. The later casts paid {2}{R} or {1}{R} and revealed the printing. Two native fixtures, nine focused Python checks including the pinned v11 replay, and the public API check passed. The 39-node spending prompt (one edge, two offers) took 715 / 733 / 5,610 µs median for projection / preparation / scoring on one CPU thread at width 160 and eight blocks (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b free casts from hand and single-card exile built in `6c0233854`.** Torch scored Yue's two private casts and decline, and Solstice's public Charring Bite and return-to-hand offers. Cast faces survived target selection and stacking with zero mana spent. Three Rust card fixtures, nine Python checks including Cascade, Foretell and the pinned v11 replay, and the public API check passed. The 20-node Yue prompt (two edges, three offers) took 52 / 423 / 3,254 µs median for projection / preparation / scoring on one CPU thread at width 160 and eight blocks (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b Etali and Planetarium free casts built in `c7dfc9476`.** Torch scored Etali's original and reopened offers, kept Charring Bite's target, and left Gray Ogre exiled on decline or stacked it above the Bite. Planetarium's decline kept the top card private and preserved the turn's use. Casting revealed the spell and consumed the use. The opponent's packed Scene matched across both declined library orders. Three Rust fixtures, eleven Python checks including the cold Etali replay and pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b paid casts during resolution built in `35340eee7`.** Torch scored and executed Chandra's paid cast or two damage, Bilbo's reduced Spew Flame with its exile replacement, and the attacking Rioter's exact linked Ty Lee. All three declines resolved as offered. Five native card checks, 13 Python checks including the pinned v11 replay, and the public API check passed. On Bilbo's 40-node prompt (three edges, six offers), one CPU thread at width 160 and eight blocks took 326 / 859 / 7,873 µs median for projection / preparation / scoring (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b announced tap costs built in `26a4d0cd7`.** The sync supplied native tap offers. Scene now shares their prompt with mana activations and links paid taps to the announced and stacked abilities. Torch scored both Rioter payers and all six Trio orders. Both Rioter branches exiled the bound card, and all six Trio branches prepared Brainstorm. Two native card tests, 12 Python checks including the pinned v11 replay, and the public API check passed. On a constructed 25-node second tap (three edges, two offers), one CPU thread at width 160 and eight blocks took 238 / 915 / 6,450 µs median for projection / preparation / scoring (30 calls after five warmups). Full Rust and CUDA checks are deferred.
   - **2b announced discard costs built in `12987f8c3`.** Torch scored all three Zei offers and both legendary Solitary Cell offers. The chosen card left the hand before mana or the draw, stayed linked through Solitary Cell’s mana prompts, and was visible to both seats on Thrill of Possibility’s stack item. Passed 28 focused native discard tests, 12 Python checks including the pinned v11 replay, and the public API check. Full Rust and CUDA checks are deferred.
   - **2b announced behold built in `80cfdeab3`.** Torch scored the battlefield Jace, hand reveal and {1} alternative. All three countered Gray Ogre and empowered Jace. The paid card stayed linked through mana payment and on the stack, with the exact hand card public at priority and only its known-hand minimum retained after resolution. Three FRA fixtures, four Python checks including the pinned v11 replay, and the public API check passed. Full Rust and CUDA checks are deferred.
   - **2b decision coverage remaining.** TLA seeds 609–616 reached game over through Scene, so continue with Step 5 and take any TLA projection failure from the smoke as the next coverage slice. Resume coverage outside TLA after the smoke and L4 optimization. Extend `managym/src/scene/` over the remaining `Decision`, `PendingChoice` and `ActionSpaceKind` arms, including resolving behold. Cover done-when 3–6 (done-when 3 over five seeds), strict capacity errors, random games without overflow, and p50/p95 rows with and without stacking. Retain seed 614’s training failure and use another fresh holdout for generalization.
3. **Checkpoints and two-family games.** Family admission, vocabulary rebinding by word (finding 6), packed
   capture and re-scoring, save/reopen, mixed evaluation through the child, scalar `sim`, native game child, Academy
   provider, search refusal; done-when 7 (Torch only; MLX deferred) and 8. *Teaches* whether the fork
   deletes cleanly on both sides.
4. **Cost and the experiment.** Matched L4 timings (done-when 9) including live-token BF16 on Scene,
   `experiments/<name>.py` on `experiments/tla_frontier.py` with both arms, `SMALL` runs first, paired seat-reversed evaluation. Rentals within the USD 50 Task cap.
5. **SMALL TLA self-play smoke.**
   - **5a built in `2dd665e6c`.** Recorded native vectors feed Scene rows to the shared collector, Torch learner and damped-policy update. Buffered stepping skips v11 row encoding and still builds the shared native viewer observation. Twenty-three focused Python checks passed, including native offer replay, action cutoff evidence, the pinned v11 pilot and Scene gradients. The public API check passed.
   - The local CPU diagnostic used the frontier w64 network, the SMALL seed (40902), two streams and float32 with identity dropout disabled. Update 1 completed two games, 274 learner decisions and nine Adam steps in 6.42 seconds. Update 2 reached `PendingChoice::ActivationX` for Katara, Water Tribe's Hope at seed 50904 after 118 committed actions. The three offers were X = 1, 2 and 3. [Replay](scene-activation-x.json) reproduces the native frame and digest. No CUDA run or rental cost was incurred.
   - **5b built in `6137e2584`.** Spells and activated abilities share the X prompt. Katara's recorded frame and state digest matched after 118 choices, and each of the three Torch-scored X offers advanced with its amount. All three waterbend branches resolved in the directed test. Twelve focused Python checks, including the pinned v11 game, and the public API check passed.
   - The two-stream w64 CPU diagnostic repeated update 1 (274 decisions, nine Adam steps), passed Katara in update 2 (775 decisions, 25 steps), and completed all 10 updates without another projection error. It trained on 21 complete games and 3,912 decisions over 124 Adam steps, used 541 MiB peak RSS, and incurred USD 0 in rentals. Repeat with the seeds and settings from `tests/training/test_scene_self_play.py`, keeping the collector and learner open across updates.
   - **5c follows.** Admit and reopen a Scene checkpoint through the Torch worker, then run the 10-update SMALL TLA recipe on rented CUDA under `--max-usd` using `experiments/tla_frontier.py`. Use Vast or Lium if RunPod refuses. Record the Etude run ID, updates and launcher cost. Resume non-TLA coverage after the smoke and L4 optimization.

## Salvage from `jack/mtg-609-v11-joins-archive` (PR #701, closed)

Kept: printed catalog enumeration, per-table archive column widths, the
counterexample position constructors. Not carried: `explicit_joins`,
`program_role`, `asks`, `retained_programs`, frame join fields, cross-record
correspondence checks. They need no successor.

## Docs to fix when Scene lands

`CLAUDE.md` says v11 is the only supported policy input and that a policy
reads no other transport; the brief supersedes it. Update that section and
`manabot/README.md` in the pass that first writes a Scene checkpoint.

## Deferred findings

- Migrating Academy, LLM text and `heuristic/choices.rs` onto the Scene view:
  separate Task if Scene wins.
- Search and belief support for Scene checkpoints: separate Task after the
  comparison.
- MLX Scene model and Torch–MLX parity: separate Task after the comparison.
- Publishing the family selector on `ObservationConfig`: decided at the release
  that retires one family.
