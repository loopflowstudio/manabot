# Scene as a graph: nodes, edges, edges in every layer

Stacked on the MTG-609 build branch. A separate build keeps extending Scene coverage and testing there; this branch does the graph transition, then merges back. Read `scratch/graph-transformers.md` (research) and the "Scene as a graph" section of `scratch/brief.md` (Jack Heart's words) first.

## Decisions (Jack Heart)
- Rows are **nodes** and arrows are **edges** ("i agree with calling rows nodes too"). Rename throughout Scene: `managym/src/scene/`, `manabot/scene/`, `manabot/backends/torch/scene_policy.py`, tests, docs. This overrides the research's "keep arrow" suggestion. No compatibility aliases: Scene is private and has no saved checkpoints.
- Every relation Arena draws or highlights between two things is an edge, derived from engine state, never card by card.

## Implementation

1. `bc898a3ea` renames Scene nodes and edges from native projection through Torch, tests and docs.
2. `c878eefd1` joins attached permanents to hosts, exile holders to visible exiled objects, and sustaining sources to their affected permanents.
3. `758bb5229` and `3535350a4` implement the trunk and acceptance tests. Each trunk block runs pre-norm attention with QK RMS normalization, bidirectional edge messages, then its feedforward layer. The prompt's subject is an ordinary `About` edge. Default heads are 5 at width 160 and 6 at width 384.

## Board relation audit

- `AttachedTo` joins the engine's attachment field to its exact host after both seats' permanents have nodes.
- `Holds` reads every live exile link whose exact exiled appearance is visible. A card that returns to the battlefield is a new appearance.
- `Sustains` joins the exact source of a continuous effect with a `WhileYouControlSource` duration to its affected permanent. Ty Lee's untap restriction records both. Ordinary end-of-turn control effects retain the source printing only.
- `Attacks` already resolves defenders through `attack_target_subject` for players and planeswalkers. `Blocks` joins declared blockers to their attackers.
- The engine has no soulbond or haunt pairing. A copy effect retains its root printing and exceptions. An entry choice is a color, creature type or card name. Neither supplies a chosen object occurrence.

## Not here
- Do not rerun or redesign the supervised binding probe (Jack retired it as a decision tool; research item 8 is superseded). Keep existing swap/blank unit tests passing.
- No logit-bias/FlexAttention variant (research Design 2) unless Design 1 is shown to fall short in training.
- No training runs; comparisons happen in self-play on the main build branch.

## Done when
Rename complete; AttachedTo and linked-exile acceptance tests pass; edge sublayer in every block with batched/scalar parity test; focused Scene tests, `cargo check` for touched crates, observability guards and `uv run python scripts/public_api.py check` pass. Commit everything, including scratch notes.

## Verification (2026-12-02, at 4471c0496)
- Release extension rebuilt from `managym/` and installed as `_managym.cpython-313-darwin.so` (7m14s build).
- `tests/model/test_scene*.py`: 58 passed in 34s, including the batched/scalar logit and two-direction gradient test in `test_scene_programs.py` and the Pacifism, Banishing Light and Ty Lee board acceptance tests.
- `cargo test -p managym-cards --test observability` (debug): 97 passed. A successful extension build covers `cargo check` for the touched crates.
- `uv run python scripts/public_api.py check`: matches `tests/public_api.json`.
