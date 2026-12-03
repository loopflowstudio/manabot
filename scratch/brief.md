# MTG-609: Redesign the policy observation format around an Arena-rich view

## Jack Heart's direction (2026-12-02, verbatim)

"yes. i think we want to take these ideas and then start a new design task of just redesiging the whole observation format it's fine to keep anything that's already working but we should rebuild from scratch and just take the parts that we like and build around the idea. The core idea here is: how are we building a representation that is as rich as Arena shows you, it is clearly more than enough to train a super agent, a superhuman agent. It gets across that it is all equally rich as tabletop plus language maybe.

Uses the infrastructure of program tokens as sort of a core idea and card embeddings that can be where maybe learning can be shared across different parts of the system. Aims to have a relatively simple observation, as simple as we can get it, by trading off some amount (1% of a complete full explanation of the rules) to make the overall system way more learnable.

Questions, especially things like facts representations: I think pushing towards sort of having one shared attention layer rather than many streams is generally good. I think this is something where I want to have: let's start it with, let's say, Neon does the kickoff. Let's have Astra review the kickoff and then have Fable integrate the feedback into one updated plan and then we'll build from there. We can use this task to do it. We don't need to land anything from this. We can just throw away the old branch and start a new"

Earlier, same review:
- "im wondering how things might be different if we tried to imagine more like representing how it would appear on arena visually to a player and less like how it exists in rust RAM"
- "and to be clear i suspect this would have implications somewhat beyond this narrow raskX this task just points st some of the gnarliest aspects of thwbcurrent design for facts and the staci andntriggers and stuff"
- "one test isnjust like thebsublime epiphany test - can the agent tell which mode correspnds to which target"
- "this is the kind of thing where i still want to be able to load old policies for some time but eventually i likely want to delete the old format"

## Process

1. Neon (agy:gemini-4-neon-high) runs kickoff → scratch/plan.md.
2. Astra (codex:gpt-6.2-astra) reviews the kickoff (concept review).
3. Fable (claude:fable) integrates the review into one updated plan.
4. Jack reads the plan; build starts from there.

## Starting material (scratch/prior/)

- concept-review-simplify-fable.html, concept-review-simplify-neon.html: the two reviews that led here (items/arrows/prompt/texts; pending segment inside attention, arrows CSR, object tags + inline programs, per-action slice keys).
- v11-joins-plan.md, v11-joins-questions.md, ship-review.html, qa.html: the abandoned v11 joins attempt (16 passes). Its branch is archived as `jack/mtg-609-v11-joins-archive` (PR #701 closed). Reusable pieces: printed program catalog (`managym/src/cards/tokens/printed_programs.rs`), archive per-table column widths, counterexample regression positions (Bumi, prepared-spell copy, Omen, Bolt Bend over two Invokers, Earth Rumble).
- Known defect of that attempt (Neon, confirmed): frame programs are dropped at priority when no frame asks — the new design must make every pending item reach the decision.

## Fixed points

- Old v11 checkpoints keep loading for a while through a deletable compatibility graph; the new format is a new `policy_input_version`, v11 removed in a later minor release.
- Done-when tests include the mode-to-target swap (Bumi / Sublime Epiphany shape: same targets swapped between modes must differ on the target's own row and be learnable) and every pending item reaching the decision at priority.
- Nothing from the old branch has to land; keep what already works on main.

## Format management (Jack Heart, 2026-12-02, verbatim)

"At this point I think we'll also... I do want to make it so that this is a totally new observation format. I'm not even sure I want to call it V13. It might be worth rethinking the way that we do observation format management.

I think we're going to want to have this in para, at least for now. We're going to have the old one and we're going to be able to run an experiment against both.

I also suspect that this is either going to be something that we throw away or that we throw away the old one. We're definitely going to want to reuse a lot of the pieces of the old observation encoder. But we might want to fork at sort of a high level so it's easier to just throw away the old one when we get there, rather than having like a million nested ifs."

So: a totally new format living in parallel with v11 (not a numbered successor by default — propose how formats are named and managed), both runnable in one experiment, forked at a high level (separate encoder/preparation/model modules sharing reusable pieces) so either side can be deleted whole without untangling conditionals.
Jack Heart: "I also think we should just go ahead and implement the literal cards of suimee Epiphany to test it"
Jack Heart: "why aren't the fax rows/badges here basically just yet more programming coatings?"
Jack Heart: "but now do badges need their own separate row or do they just get directly installed on the objects which they modify?"

Jack Heart (2026-12-02, verbatim): "my biggest concern is probably around the longer attention. I think it's ultimately going to be worth it and there are bigger problems, like scaling the number of tokens, that I think are more likely to be problematic than triggers on the stack (although certainly you can have lots of triggers that are on the stack too).

We might have ways of wanting to duplicate those in representation. One thing to think about is the same way that on Arena you can show just 5 untapped tokens of the same type as one object with an X5. That's something we could consider representing or putting into the representation here and sort of collapsing shared triggers.

I think it gets a little more complicated with triggers but basically if you have 5 died triggers all the same type, then I think you can probably collapse them."

Jack Heart (2026-12-02, verbatim): "But anyways that's one idea: sort of collapsing items in the attention representation, which is something that also Academy wants to do. There's probably some shared code there that we could use/put into the engine.

Also Mana Payment needs to do something similar, where it needs to tell, "Oh are two islands equivalent?" There's a lot of this needing to sort of put objects into equivalence classes that I think should be really core infrastructure of Manageem.

But are there other things that we might want to consider as part of the plan to really try to mitigate the potential downside of a larger attention stream?"
Jack Heart (on "Jagged live-token attention ... so cost follows live rows"): "I think the initial tests on this failed to produce positive results, which certainly doesn't mean that it never will, but worth figuring that out before we rely on it, at the very least"

Jack Heart (2026-12-02, verbatim): "well large CUDA batches, to be fair, are the biggest thing so that makes me actually pretty positive on it. I think maybe we abandoned it a little too quickly and that was more of a previous regime.

I will say this could be enough of a reason to sort of abandon MLX support. I think we should check: what are the latest figures on MLX versus MPS support on both my M4 and my Mac Mini? I'm really only concerned about evaluation on those machines. I basically never do any substantial training runs on those machines. If MLX isn't giving at least a 25% speedup over MPS on those machines, then I think we should just kill MLX, not worry about it for this, and just simplify things.

Anyways I should say I'm willing to do that. If MLX is a 25% more win, I'd rather not if we can avoid it and it is an independent decision from this. I want to focus this on this task. The high-level goal is what's going to work well, learn quickly (timed, wall time), and also more importantly, learn reliably and not get stuck on the hero recipes on CUDA."
Jack Heart: "Okay I think I've given enough direction. Keep it moving forward. Let's go"

Jack Heart (2026-12-02, verbatim): "I think we might be at a rate limit for RunPod right now but we can use Bast or AWS machines as necessary to train this. I would say let's keep it under $50 and spend as little as possible. Do small runs, the 10 update runs initially, and only as we get further along, start to do maybe a medium run. You are approved to spend some money to get this going"

## Card identity dropout (2026-12-02)

On the five-seed probe, seeds 612 and 613 fit every training creature and missed on unseen printings. The suspected cause is memorising per-card ID embeddings (`cards(row_cards)`) instead of reading programs. Asked about the per-card ID embedding being a shortcut, Jack Heart said: "drop out on the id during training maeks a lot of sense".

## Program encoder is a learnability axis (2026-12-02)

Asked whether the program encoder should be its own tiny transformer (contextual per-token states, rows pool the whole program, target arrows pool their instruction span from that same encoding, instead of today's `programs[arrow_text]` that encodes the span as a separate out-of-context program), Jack Heart said: "i think this is going to be a huge part of figuring out learnability under the new encoding scheme. i dont think we can do that without making sure that we are at least trying the reasonable things on this aspect"

On the probe's trunk-depth factor of 1 vs 4, Jack Heart said: "trunk attention depth of 1cant possibly be right"

On trunk depths to try, Jack Heart said: "yeah i would think start with like, 3, 6, 8, 12"

On the 120-run grid, Jack Heart said: "i dont know that we should do the full grid"

On how to run the sweep, Jack Heart said: "we might want to pick our best guesses / versions that we think are most liekly to "work if not be optimal" and allow us to test the best of the others"

On seeds per arm, Jack Heart said: "i think 3 seeds is more than enough"

On ordering, Jack Heart said: "Lets make sure to do some optimization passes on a realistic large model before doing too much oomparative training"

On the probe recipe (600 updates of 4 decisions), Jack Heart said: "6 updates of 4 decisions eac is kinda tiny"

On how to judge encoder and depth choices, Jack Heart said: "should we be doing more "normal" trianing" … "rather htan trying to design the right probe"

## Scene as a graph (2026-12-02)

Jack Heart asked "what do you think about calling arrows edges and conceptualziign the whole thign as a graph", then asked for research on graph transformers fitted to Scene (scratch/graph-transformers.md), and said: "after the research comes back, ten go ahead and spin a worker to do the transition. try to let the other testing continue since i think mostly probably lessons should translate"

Jack Heart, on vocabulary: "i agree with calling rows nodes too" (so Scene rows become nodes and arrows become edges).

Jack Heart asked "would an aura have an edge to a creature" and "what about o ring to its exile taret". At 2026-12-02 neither exists on the board: `AttachedTo` is emitted only for a replacement's enters-attached choice (`managym/src/scene/replacements.rs:108`), and the only remembered-object edge comes from delayed triggers (`managym/src/scene/delayed.rs:56`). Transition worker scope: every relation Arena draws or highlights between two things is an edge, derived from engine state, with the Aura and the Oblivion Ring links as acceptance tests.

The transition projects standing attachment, linked-exile and sustained-effect
edges, with Pacifism, Banishing Light and Ty Lee as directed examples. Every
trunk block exchanges instruction-conditioned messages between endpoint
nodes. See [Graph transformer research](graph-transformers.md) and the
implementation and verification in [the plan](plan.md).

## Coverage vs. self-play (2026-12-03, Task conversation)

TLA seeds 609-616 reach game over through Scene. Steered the build to SMALL self-play smoke runs next; coverage outside TLA waits until after smoke and L4 optimization, and smoke failures pick the next coverage slices. (Operator decision, reversible.)

## Collapsing decisions; coupling Scene and Academy (2026-12-03)

Jack: "why is this so card specific" … "i dwonder if these could be collapsed even more" … "i do wonder if having more coupling between Sceen and Academy could actually be a boon in this world because it helps us move out of Rust representation land and into agent mental model land"

## Redesign around what the agent sees (2026-12-03)

Jack Heart (verbatim): "This redesign of the observation encoding scheme is promsing, but we've gone through ~40 updates as it rewrites the exact scheme for each slightly different offer presented by each card. This suggests to me that we haven't abstracted far enough to the high level idea of designing an encoding that represents what an agent "sees" as opposed to how it it is maintaiend in the engine.  Furthermore, in mtg-659 we are talking about putting in card predictions (potentialyl conditioned on deck predictions) as more nodes in this graph in order to make the model steerable with "reads" and support counterfactual strategy ("what if they had X in hand?" "what if we think its 50% likely they have X in hand?")"

Proposal: [redesign.md](redesign.md). Not yet accepted.


## Converged redesign: Player / Object / Effect / Turn + DecisionView (2026-12-03)

Jack Heart approved the converged redesign in `scratch/redesign.md` and bound `session_0dc127abfbea4a5685ce1cc98da81e18` as the MTG-609 task session to write the plan and restart implementation and experimentation:
- Node kinds renamed to **`Player` / `Object` / `Effect` / `Turn`** (`Effect` instead of `Item`/`Text`, plus `Turn` holding the game clock and fixed Comprehensive Rules rulebook).
- **6 closed edge kinds** (`answers`, `source`, `affects`, `attached`, `attacks`, `blocks`); committed answers and legal offers are both `answers` edges with span pointers into holder text, plus lightweight `Effect` pile nodes for multi-card offers.
- **Exhaustive `DecisionView`** in the engine keyed on `(decision, action)`, shared with Academy (deleting the 53 `PromptKind`s, 56 `OfferRole`s, and per-decision `offers.rs` arms).
- **`offered` edges flow through per-block edge messages** with an `is_offered` bit and separate degree normalization (zero extra attention tokens; trunk and value head see legality; full `Offer` nodes kept as fallback arm).
- **Cached static `card_bank[def_id]` + flat packed Rust batch** built before `pool` nodes.
- **Belief/steering schema hook kept (`count: f32` + `certainty: f32`, `pool` nodes, no default prior hand nodes)**, while the **card-belief / counterfactual steering experiment is deferred to a later Task** (starting with read-sensitivity and sampled worlds before any $\alpha$-curriculum training).


## ML-parity review, drop `self.cards`, and `ml-research` wave (2026-12-03)

After R11's first update-400 result on seed 40904 (Scene 17/64 vs. v11, 1.20× active time, 31/32 vs. own u50), Jack Heart reviewed the Scene vs. v11 architecture diff and directed:
- **Wave & graph:** `belief-and-search` renamed to `ml-research` (`graph: ml-research`), `MTG-609` moved to `ml-research`. `ml-review` pinned to Astra (`codex:gpt-6.2-astra`), `realign` on `ml-research` pinned to Neon (`agy:gemini-4-neon-high`), `ml-implement` on Sol (`codex:gpt-6.2-sol`).
- **Principled parity with v11:** Inspect every divergence between `ScenePolicy` and `v11` (`ActorCritic`) and eliminate unprincipled Pass-1 stubs / confounds before launching another paid comparison:
  1. **Drop `self.cards` (per-card ID embeddings) and `identity_dropout` completely**, matching v11 (`SemanticCardEncoder` has no card-ID table in TLA). Eliminates the on-policy `damped_policy` dropout mismatch between collector and learner and makes unseen-card generalization structural. Resolve `TokenKind::DefinitionRef` via `card_bank[def_id]`.
  2. **Upgrade critic & policy heads to v11 parity:** 2-layer ReLU MLP critic over count-weighted mean of all nodes (+ `(viewer, Turn)`), `ReLU` + `layer_init(..., gain=0.01)` on the policy logit layer, 2-layer `ProjectionLayer` on node columns, and per-stream normalization in `encode_nodes`.
  3. **Add missing observable facts:** `summoning_sick` on battlefield `ObjectNode` and `lands_played_this_turn` on `Player`.
  4. **Evaluate core Scene choices cleanly:** `encoder="gru"` (matching v11) vs. `encoder="transformer"`, trunk depth / `lr_max`, and whether explicit Arena card-frame columns (layered card types, mana cost, evergreen keywords) earn their place — then rerun the paired CUDA comparison against v11 with an actual best v1 for Scene.
