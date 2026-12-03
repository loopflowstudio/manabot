# Scene as a graph: nodes, edges, edges in every layer

Stacked on the MTG-609 build branch. A separate build keeps extending Scene coverage and testing there; this branch does the graph transition, then merges back. Read `scratch/graph-transformers.md` (research) and the "Scene as a graph" section of `scratch/brief.md` (Jack Heart's words) first.

## Decisions (Jack Heart)
- Rows are **nodes** and arrows are **edges** ("i agree with calling rows nodes too"). Rename throughout Scene: `managym/src/scene/`, `manabot/scene/`, `manabot/backends/torch/scene_policy.py`, tests, docs. This overrides the research's "keep arrow" suggestion. No compatibility aliases: Scene is private and has no saved checkpoints.
- Every relation Arena draws or highlights between two things is an edge, derived from engine state, never card by card.

## Build
1. **Rename** rows→nodes, arrows→edges (types, fields, roles enum e.g. `EdgeRole`, functions, Python input fields, tests). One mechanical commit.
2. **Edge coverage on the board.** Add standing edges the board lacks:
   - `AttachedTo`: every attached Aura/Equipment/Fortification → its host (Scene v0 dropped this; v11 had it as a link column). Acceptance test: an Aura on a creature produces the edge, and changing the host changes the host's and Aura's outputs.
   - Linked exile: a permanent holding cards in exile until it leaves (Oblivion Ring / Jailer style, v11 `has_exile_link`) → each card it holds, role e.g. `Holds`. Acceptance test with a real catalog card of that shape; the exiled card's identity reaches the holder.
   - Audit the rest from engine state and add what exists in the engine: soulbond pairs, haunt, temporary control source, copy-of, "chosen" objects recorded as a permanent entered, attack target (player/planeswalker) if missing. List what you added and what the engine does not model in the plan.
   - Keep `policy-input-shows-everything`: observability guards stay green.
3. **Edges in every layer (research Design 1).** In each trunk block, a sublayer beside attention: for each edge a, `z_a = GELU(W_s u_s + W_t u_t + U e_a)` from current endpoint states and the edge vector (instruction span, role, operand/amount); add an output message to the target and one to the source, summed, weighted by sender stack count; output weights zero-initialised. Delete the one-shot `to_target`/`to_source` messages, and turn the prompt `about` special case into an `About` edge. Must work batched (packed jagged rows) and in scalar CPU forward; add a test that batched and per-scene logits/gradients agree.
4. Keep the trunk as the current Scene baseline otherwise (pre-norm, QK RMS norm, aligned heads: width 160 → 5 heads; width 384 → 6 heads).

## Not here
- Do not rerun or redesign the supervised binding probe (Jack retired it as a decision tool; research item 8 is superseded). Keep existing swap/blank unit tests passing.
- No logit-bias/FlexAttention variant (research Design 2) unless Design 1 is shown to fall short in training.
- No training runs; comparisons happen in self-play on the main build branch.

## Done when
Rename complete; AttachedTo and linked-exile acceptance tests pass; edge sublayer in every block with batched/scalar parity test; focused Scene tests, `cargo check` for touched crates, observability guards and `uv run python scripts/public_api.py check` pass. Commit everything, including scratch notes.
