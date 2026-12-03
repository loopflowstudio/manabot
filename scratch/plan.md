# MTG-609: Arena-rich policy observation

**Active design (2026-12-03 converged redesign):** [scratch/redesign.md](redesign.md).
Replaces the per-decision Scene projection (`managym/src/scene/`, ~40 card-specific
passes) with a closed "text with blanks" ontology (`Player` / `Object` / `Effect` /
`Turn`, 6 edge kinds, a native decision view covering every `Decision` arm, `offered`
edges in per-block messages, cached static `card_bank`, and `count` + `pool` nodes). Direction is [scratch/brief.md](brief.md). Earlier kickoff (`95abcf478`) and
concept reviews (`03f3c1f9f`, `9f1109776`, `fb2cfa013`) are archived below; all
directed fixtures, the GraphGPS trunk, recorded vector self-play (`2dd665e6c`),
and Scene checkpointing (`4ced49b24`) carry forward.

## Done so far

Detail for every finished slice is in its commit and in `scratch/questions.md` under the slice's heading.

- **Pass 1** (private Torch decision): payment `51b35d764`, printed-order mode picks `fd9744466`/`570e8ca15`, native rows and offers `2172fa754`, Sublime Epiphany `f6a8f200b`.
- **Pass 2** (every decision): priority names the top stack item `f1161ecb0`; 2b coverage from `420f5c3ec` through `80cfdeab3` (board, combat, delayed and prepared triggers, faces, replacements, effect execution, damage assignment, mulligans, activations, searches, payments, ordering, scry/surveil/Learn, legend rule, copies, naming, manifest, foretell, free and paid casts, tap/discard/behold costs). TLA seeds 609–616 and Foundations train-pool games reach game over through Scene.
- **Pass 5** (self-play): recorded vectors feed Scene `2dd665e6c`, `ActivationX` `6137e2584`, checkpoint admission and `tla_frontier.py` wiring `4ced49b24`.
- **R1** `9451a6f75` packed native decisions and cached printed programs (warm prep+forward 2.2–3.9× faster locally).
- **R2** `7288d22b7` native decision view: four node kinds, six edge kinds, one offered answer edge per legal slot.
- **R3** `79cacb6f9` offered and committed messages in every trunk block; critic reads chooser and turn.
- **R4** `4c0b4c141` stacks preserve logits/value/gradients; disclosed pools count reveals once.
- **R5** `29e18e0e8`, `f38173568` mixed Scene/v11 vector, scalar, evaluation-child and Academy play; both families finished 10 BF16 updates on one Colab L4 (Scene ≈USD 0.04, v11 ≈USD 0.03). Scene update 1.55× v11 (host preparation 5.25 s vs 1.62 s is the widest gap). Eight crossed TLA legs replayed for both CPU and CUDA checkpoints. [Report](../experiments/reports/tla-scene-v11-small.md). Done-when 7, 8 and 9 are met at SMALL size.
- **R6** `dbf6a938c` puts the decision view in Scene, admits shared settings before collection and play, separates typed edge labels from literal text, and retains the decision when projection aborts collection. The deletion inventory is below.
- **R7 implementation** `7c265b027` cuts packed host preparation by 28% during collection and 43% in learner chunks on the same TLA rows; `5103dd05c` and `5c9457f0d` declare and freeze the paired 400-update comparison, with R6's remaining training and evaluation readers repaired (`565e66d90`, `5103dd05c`).
- **R7 admission** `13821863b` raises the rental cap. Etude submission `bc449ca637d9` assigned four single-run RunPod L4s at `2dea9c7fc`.
- **R7 measurement** `18e95bfb4`: both Scene seeds reached u400 and all four rentals ended. Both v11 controls stopped on missing `HybridAnnouncement` tokens. The sole matched pair, u50 at seed 40902, replayed 64/64 legs. Scene scored 3/64 and took 1.26× v11's active time. [Report](../experiments/reports/tla-scene-v11-medium.md).
- **R8** `89834795f`, `08fe66db3`, `14f591702`: Scene replaced one unreadable game and completed an update, stopped with the token key over the bound, and replayed its receipt. The seeded v11 game encoded hybrid payment through game over. All-Scene receipts carry decision settings.
- **R9** `3bd6423f9`: All 320 CPU legs replayed. Scene u400 beat its own u50 28/32 on both seeds, scored 16/32 and 13/32 against fixed v11 u50, and scored 2/32 and 0/32 against `native-v4`. The self-comparison meets the rerun gate. [Report](../experiments/reports/tla-scene-v11-medium.md#retained-scene-endpoints-on-local-cpu).
- **R10** `256cd61df`: Froze the matched MEDIUM rerun and both fixed anchors, tested the four training declarations, and replayed 12 smoke legs across the matched and anchor routes. [Report](../experiments/reports/tla-scene-v11-medium-rerun.md).
- **R12a** `0eb1967bf`, `92e9f4464`: Scene now uses printed programs, CPU train-mode forwards agree before and after ordinary Adam, and the v11-style heads and projections pass the stacking and span checks. CPU GRU learner forward/backward rose 3% at the same width and depth. [Evidence](questions.md#r12a-model-parity). R12c found that the same check fails with fused Adam (model-level cache keyed by version counters; R12d).
- **R12b** `f281d5af9`: Scene reads effective board facts, drops the Turn rulebook programs, and reopens a CPU-trained checkpoint for nine scalar, mixed-vector and evaluation-child replays. [Evidence](questions.md#r12b-board-facts-and-cpu-replay).

Spend so far: USD 2.76 settled for MEDIUM and about USD 0.07 for SMALL, of the USD 50 cap.

## Earlier review dispositions (settled, do not re-litigate)

- Modal choice (`9f1109776`): shared modes rule, printed-order picks, `chosen_modes`, Azula converted.
- Priority (`fb2cfa013`): Q1a priority `about` = top stack item (built); Q2a done-when 2 and 3 require the criterion on every one of five seeds; Q3a combat/zone widening after the probe (built). The first probe miss was an optimizer stall on seed 609, not missing input.
- Learning probe status (`experiments/reports/scene_mode_binding.md`, `e8cabc41a`): targets 40/40 on every seed; priority clears all cells only on 609/611; 612/613 miss held-out printings; 614 stays at chance on Azula priority. No encoder variant earned a default. The learning comparison now belongs to the self-play experiment (Pass R7).
- `CreateTokenCopy` over a departed target reads last known form (CR 608.2h).

## Concept review 2026-12-03 (second, at `6953c71a5`): settled

F1 (unreadable decision settles one game, `GameOutcome="unreadable"`), F2
(`HybridAnnouncement` registered here; **for review:** split to its own PR if
this branch does not land soon), F3 (Scene anchors) and F4 (decision-only
`replay_config`) closed in R8/R9. Detail in git history of this file.

## ML-parity review 2026-12-03 (Astra, at `251b6de12`; page `scratch/concept-review.html`)

Headline: **a saved Scene policy does not reproduce its own collection
distribution.** Seed-40904 u400 raw checkpoint (sha256 `755c60e9…`), CPU fp32,
`priority_root(("Opt","Unsummon","Island"),("Island","Island","Hill Giant"))`,
seed 609: train-mode max |Δ legal log-prob| 0.0083, |Δ value| 0.035; eval-mode
control 2.4e-7 / 1.5e-8. Cause: `identity_dropout` redraws a whole-lookup mask
on every forward while the collector runs in `.train()` under `no_grad` and its
RNG snapshot covers only the action sampler. The R11 17/64 result therefore
measures this implementation, not the Scene representation.

Findings, each scheduled in R12 below:

- **M1 Card identity.** `input.py:54–86,205–219,395–399` splits printed text by
  definition reference; `scene_policy.py:299–315,348–422` embeds a learned id at
  the node and inside words; `scene/checkpoint.py:23–71` and
  `backends/torch/checkpoint.py:365–384` bind/reorder those rows. Delete the
  split, `node_cards`, dropout config and card-weight rebinding. A printing is
  its public program via `card_bank`; a `DefinitionRef` inside an instruction
  expands to the same content on the host (live reference closure, back-edge
  to the generic reference marker on a cycle; 295/1,616 catalog definitions
  hold references, Hare Apparent self-references). Keep catalog coordinates
  for host lookup, word binding and printed-content digest. Naming keeps a
  public name literal on name/group endpoints and committed choices (Bear Cub
  and Runeclaw Bear have byte-identical programs).
- **M2 Critic.** `scene_policy.py:214–217,513–525` vs `policy.py:238–251,991–1015`:
  use `sum(count·relu(W h + b))/sum(count)` over live nodes (fp32 accumulate),
  concat viewer and Turn rows, hidden ReLU layer, scalar out. Pooling physical
  rows or pooling before the nonlinearity is wrong (three Islands → one row).
- **M3 Actor.** Keep source/target/binding/multiplicative inputs; hidden linear
  via `layer_init`, final gain 0.01, zero bias, ReLU.
- **M4 Projection.** `scene_policy.py:423–436`: one two-layer `ProjectionLayer`
  per kind; printed-card stream, summed live text and node columns each get
  their own LayerNorm; absent streams are exact zero. Multiplicity stays in
  the count path.
- **M5 Turn rule names.** Delete the nine constant rulebook words copied onto
  every Turn (`scene/mod.rs:971,1103–1113`). **Taken (headless), for review:**
  revisits the redesign's fixed rulebook; alternative was keeping it as a
  harmless constant. Passed over because it is a constant offset the Turn kind
  embedding already supplies, and it costs preparation every frame.
- **M6 Board facts (Q1a taken).** Readiness from the shared predicate at
  `agent/observation.rs:1875` (haste, layered creature status);
  `lands_played_this_turn` on the active Player (zero otherwise; effect-put
  lands do not count; not v11's `LAND_ENTERED`); effective type and evergreen
  keyword changes from the viewer-safe characteristics (earthbent land →
  creature with haste); token status (Epiphany copy); spent exhaust (Bitter
  Work in 3 frontier mains, Mai in 8). Redundant printed mana/frame columns are
  a later one-factor test, not in the first comparison (Q1b passed over).
- **M7 Encoder (Q2a taken).** Contextual packed GRU, depth 2, LR cap 1e-4,
  preserving native instruction spans. No depth/LR change in the first
  comparison. Q2b (one-factor development screen before the paired run) passed
  over: a one-seed screen cannot settle strength, and changing several things
  at once would blur the result.
- Kept as intentional differences: shared board attention, six relation kinds,
  offered/committed split with per-direction/per-status degree sums, log-count
  key bias, pre-norm graph trunk, zero-init message outputs (gradients verified
  nonzero after one step).
- Offered edges carry private legality; a belief encoder (MTG-659) must derive a
  viewer-only input before message passing. Deferred below.

## Outcome

A second policy input, built from what a player sees on Arena, that trains and
plays beside v11:

- One row per visible thing (players, cards, permanents, pending items,
  continuous effects, one prompt) in **one shared attention stream**, linked by
  typed arrows. **One program-token encoder** serves printings, runtime
  programs, arrows, badges and choice offers.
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
   (frontier comparison arms disable history and belief).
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

### Converged Scene ontology (`scratch/redesign.md`)

Replaces the 9-node / 53-`PromptKind` / 56-`OfferRole` / 38-`EdgeRole` schema
and the 2,478-line per-decision match in `scene/offers.rs` + `replacements.rs`:

- **4 closed node kinds:**
  - **`Player`** (2): viewer and opponent (`life`, `is_viewer`, `active`,
    `library_count`, `hand_count`, `mulligans`, `kept_opening_hand`) + floating
    mana pool text. No `PlayerFact` badges.
  - **`Object`**: any card, permanent, token, spell, revealed card, read, or
    unseen deck `pool` entry in a zone (`zone`, `owner`, `controller`,
    battlefield stats when in play, `rank`, `count: f32`).
  - **`Effect`**: live non-card rules text — stacked abilities, waiting/delayed
    triggers, continuous effects, resolving effects, and lightweight pile nodes
    for multi-card offers (`ChoosePile` / `PartitionPiles`). Columns:
    `viewer_controls`, `stack_depth`, `x`.
  - **`Turn`** (always 1): game clock (`turn`, `phase`, `step`,
    `step_after_passes`, `remaining`). The fixed nine-word rulebook is
    removed in R12b (M5).
- **Six edge kinds.** `answers` binds the holder to the target or choice.
  Committed edges name their relationship with `AnswerLabel`. Offer edges
  retain the original action slot and the offer text or amount. The other
  kinds are `source`, `affects`, `attached`, `attacks`, and `blocks`.
- **Native decision view.** The exhaustive `Decision` projection lives
  in `managym/src/scene/`. The holder gets an `AskTerm` and live prompt text,
  or a span of the consuming instruction for target choices. Unfocused offers
  use a self-edge and multi-card offers point to an `Effect` pile. Academy's
  widget and decision-surface migration remains deferred.
- **Model & speed:**
  - **Cached static `card_bank[def_id]` + flat packed Rust CSR batch** lands
    first (before `pool` nodes add 40–50 extra nodes), eliminating per-forward
    printed-text re-encoding and Python tuple churn in `input.py`.
  - **`offered` edges flow through per-block edge messages** with an
    `is_offered` bit and **separate degree normalization** (zero extra
    attention tokens; trunk & value head see legality, castability, and piles;
    full `Offer` nodes kept as fallback arm; drop `offered` edges for future
    viewer-safe belief encoders).
  - **Offer readout** uses concat/multiplicative interaction
    `[h_from, h_to, e_binding, h_from * e_binding]`; **value head** reads
    `(viewer_player, Turn)`.
- **Stacking (`×N`), `count`, and `pool` nodes:**
  - Every node carries `count: f32` with `+ log(count)`
    augmented-key attention bias (jagged-SDPA compatible) and count-weighted
    messages/pooling.
  - `known_hand`, `known_library`, and open-decklist `pool` cards are emitted
    as regular `Object` nodes (`no default hypergeometric prior hand nodes`;
    read mass subtracted from `pool`).
  - Card-belief predictors and counterfactual steering (read-sensitivity check
    → sampled worlds → $\alpha$-curriculum) are deferred to a later Task.

### Equivalence classes are engine infrastructure

Stacking reads managym's existing equivalence module, `managym/src/flow/interchangeable.rs` (fail-closed rules interchangeability; already folds action spaces with `fold_action_space`, `partition_interchangeable_permanents`, `deduplicate_interchangeable_targets`, and serves mana payment). Scene adds viewer indistinguishability on top, exposed natively so Scene stacking, Academy's "×N" display, and offer folding share one answer.

### Sequence-length budget

Per layer, attention costs about 2·n²·d and projections plus feed-forward about 20·n·d² (feed-forward width 8d), so quadratic cost only dominates past n ≈ 10·d (≈1,600 rows at d = 160). Levers, in order:
1. Cached static `card_bank[def_id]` + flat packed Rust CSR batch (eliminates per-step printed-program transformer runs).
2. `offered` edges in per-block messages (zero extra attention tokens for offers).
3. Stacked nodes (`count: f32`, `+ log(count)` key bias).
4. `pool` nodes only (no doubled prior hand nodes).
5. Live-token jagged attention in BF16 on CUDA training; padded/bucketed forward for small-batch evaluation.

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
  V11-only vectors use fused step-and-encode. Vectors with Scene step once,
  group live slots by the acting policy, and encode each decision once.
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

## Review targets (R12d must make these true)

Review at `f9d449632` (page `scratch/concept-review.html`): targets 2–5 of R12
are met (card identity from public content, v11-style heads/projections,
effective board facts, family/checkpoint boundary; R12a–R12b evidence). Targets
1 (rollout parity) and 6 (paired result) fail on one cause: Scene's encoded
printings live on the model keyed by PyTorch version counters, which fused Adam
does not advance, so the next collection reuses pre-step card vectors (CPU
value error 0.027, L4 BF16 0.031; emptying both dictionaries restores 2.4e-7).

1. **Encoded printings belong to the frozen inference owner (Q1a taken,
   headless; for review).** Each `CollectionSession.scope`, the evaluator's
   fixed-policy closure, scalar play and Academy's loaded session own an
   initially empty table of detached pooled printing vectors on their device
   and precision, released on exit. No model-level dictionaries, no
   version-counter checks, nothing in checkpoint or optimizer state, no shared
   table between independently loaded policies. Unscoped forwards use a
   temporary table and stay correct when weights change
   (`test_scene_programs.py:185`; its warm-cache call-count assertion moves into
   an explicit scope). Alternative 1b (keep the model cache, invalidate at
   weight writers / optimizer post-step hook) passed over: it makes every
   weight writer responsible for inference state. Disabling fused Adam passed
   over: it changes the timed treatment.
2. **One pooling path.** `scene_policy.py:346–418` pools twice (learner
   `CardBatch` vs collection's split token states with manual sum/mean). Cache
   misses and differentiated rows both go through `prepare_card_batch` and the
   same learned reduction; only final pooled vectors are cached (no 164 retained
   token vectors). Live instruction-span states stay in their own forward.
3. **Fused-Adam regression through real collection and learning.**
   `tests/training/test_scene_self_play.py:77–115` moves the optimizer step
   between scopes (production closes collection before `learn`,
   `self_play.py:909–941`), forces fused Adam on CPU through `Learner.step`,
   warms one printing before the mixed batch, checks every legal
   log-probability and value at the existing fp32/BF16 tolerances, and proves
   reuse inside one scope and fresh encodings in the next. Must fail on
   `f9d449632`.
4. **Synced engine payment authority.** After sync with `main` (`7b6a7834c`
   merged `CostComponent::Remove` into `RemoveCounters { from, kind, remaining,
   choosing_from }` and `Game::removable_kinds`), Scene's `choices.rs`
   (~501, 525, 1863) uses the merged authority for resolution and announcement,
   exposing remaining amount, selected object and eligible kind; Hopeful
   Initiate's +1/+1 payment across two creatures and Quilled Greatwurm's mixed
   kinds stay distinct offers (main's `vow.rs::trainee_counters_move_on_death_and_trigger_laid_to_rest`
   and the FDN Greatwurm payment test through Scene).
5. **Paired result (Q2a taken).** At the repaired revision: L4 BF16 gate passes
   after a fused-Adam step, ten-update smoke writes a raw checkpoint that
   replays, with per-row prep/forward/backward timing; only then train Scene
   seeds 50903/50904 to u400 and score against the retained v11 u400 controls
   (replayed on the synced engine first), fixed anchors and own u50, both seats
   and decks, whole-deal intervals. Prediction, crossings and the USD 12 cap
   stay as frozen at `83be8c72f`; the failed setup (attempt `cbb3313c8ff6`) and
   repaired revision are recorded together in
   `experiments/reports/tla_scene_parity.md`. Alternative 2b (end the paid
   comparison at the failed smoke) passed over: the cap is unspent and the
   cause is understood.

## Next passes

- **R11 (training complete, `2151e94cf`).** Scene 40904 u400: 17/64 vs v11 u400
  (whole-deal 95% CI 17.2–34.4%), 31/32 vs own u50, 0/32 vs heuristic; 1.20× v11
  active time. These measure the pre-R12 architecture (identity dropout and the
  same version-counter cache). [R11 report](../experiments/reports/tla-scene-v11-medium-rerun.md#launch-record).
- **R12c** (`7106af1ab`): L4 parity failed after fused Adam; rental deleted, no
  u400 submitted. [Report](../experiments/reports/tla_scene_parity.md#launch-record).
- **R12d implementation and smoke** (`0ebc997d0`, `74dcac09c`, evidence
  `5fb5d9c7d`). Frozen inference scopes own pooled printing vectors. Merged
  counter payments, CPU fused-Adam parity, L4 BF16 parity and u10 Command replay
  passed.
- **R12d paid comparison (running).** Score seeds 50903 and 50904 from the
  repaired revision against the pinned v11 controls, native-v4, fixed v11 u50
  and own u50. Record scores, timing, errors and rental cleanup in
  [the parity report](../experiments/reports/tla_scene_parity.md).
- **R13 — report and ship.** If Scene still trails, name the next one-factor
  screen (printed-frame columns, transformer encoder, depth, LR) on a
  development seed confirmed on fresh seeds, as a follow-up Task. Remaining
  done-when 3 (five seeds) and 4–6 on the current view folded in where cheap;
  full Rust debug suite and Engine Budget in CI.

## Salvage from `jack/mtg-609-v11-joins-archive` (PR #701, closed)

Kept: printed catalog enumeration, per-table archive column widths, the
counterexample position constructors. Not carried: `explicit_joins`,
`program_role`, `asks`, `retained_programs`, frame join fields, cross-record
correspondence checks. They need no successor.

## Family deletion inventory

- **Retire Scene.** Delete the native `managym/src/scene/` directory and its
  private `Env` / `VectorEnv` registration and Scene row bindings in
  `managym/src/python/`, `agent/env.rs` and `agent/vector_env.rs`. Remove
  `manabot/scene/`, the Torch `scene_policy.py` and Scene checkpoint receipt
  and loader branches, the Scene evaluation reader, and Academy's Scene session
  and `managym/policy.py` live projection hook. Remove Scene recipe settings, probes and fixtures
  and collapse the rollout and evaluation input interfaces to v11. Keep
  installed catalog tokens, native action metadata, captured decision
  evidence, and historical reports and checkpoints.
- **Retire v11 after public deprecation.** Delete the Rust v11 policy encoder,
  layout and CSR record machinery under `agent/` and `policy_input/`, the
  fused Python buffer bindings, and the v11-only native record vocabulary and
  memory columns. Remove Python v11 `ObservationSpace` / `ObservationSelection`,
  readings and packed-field preparation, the v11 rollout and evaluation
  readers, and v11-only Torch policy modules and MLX policy loader. Port or
  retire dependent search, belief and memory readers and the published
  library entry points first. Keep authoritative action spaces, viewer
  `Observation` and its continuation, effects and event projection, Commands,
  replay, shared catalog and lookup keys, the `Prepared` handle and shared
  training/device interfaces. Frozen v11 artifacts keep their bytes and get a
  typed last-supported-release admission error.

Each removal includes the family registration branches at checkpoint,
recipe, evaluation and scalar admission. Both routes already share the
decision settings and recording, but deleting v11 also requires a public
library migration and accounting for these v11 consumers.

## Deferred findings

- **Scene history (concept review Q4a):** Arena shows a log and the last play; v11 can read decision memory and history events, Scene refuses both. Separate Task: decide whether recent events become nodes, edges on existing nodes, or stay out. The frontier sets neither decision-memory capacity nor an event-history model in either comparison arm.

- **Card-belief & counterfactual steering experiment (MTG-659 follow-up):**
  attach learned hand/deck predictors as fractional `Hand`/`Pool` reads (`pool
  -= read`); run read-sensitivity check (reveal true hand to a frozen policy)
  and sampled worlds first, then $\alpha$-curriculum / truthful-hint training
  only if read sensitivity shows a lever to steer.
- Migrating Academy `DecisionSurface` / inspector, LLM text and
  `heuristic/choices.rs` onto `DecisionView` / Scene: separate Task after Scene
  vs. v11.
- Moving engine answer storage into one unified `Answer` list on holders:
  separate Task.
- Search and belief support for Scene checkpoints (drop `offered` edges for
  viewer-safe belief encoding): separate Task after the comparison.
- MLX Scene model and Torch–MLX parity: separate Task after the comparison.
- Publishing the family selector on `ObservationConfig`: decided at the release
  that retires one family.
- **Printed-frame columns** (mana value, cost, printed type columns): File
  Task — one-factor learnability test after R12c (review Q1b).
- **Sideboard projection** (Pop Quiz / Learn needs the viewer's disclosed
  inventory; preserve the controlled-player Learn fixture): File Task — no
  Pop Quiz in frozen TLA mains, so it does not affect this comparison.
- **Shared Torch primitives on v11 retirement** (review, Drop for now): Scene
  now uses `ProjectionLayer` and `layer_init` from v11's `policy.py`; the v11
  deletion inventory must keep them with the GRU and attention helpers.
  Recorded in the inventory note above when v11 retirement is planned.
- **Viewer-only belief input** (strip offered edges, offer-created nodes and
  spans before message passing; compare states with different private legal
  sets): belongs to MTG-659.
