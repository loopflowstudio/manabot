# Ship review

## Jack Heart’s words

From the timing feedback recorded on MTG-586.

> looks acceptable, but not clearly better

> yeah kinda by design, new cards --> new mechanics

From the MTG-587 handoff.

> PRs generally grow until they either include a ton of cards (which will surely have SOME new code) or include some major new mechanics

## Headless decision

Advance the split as groundwork. A narrow edit gains time, while a
mechanics edit still reaches state and the engine. MTG-587 already owns
that path. The local cold build took 22% longer. Ubuntu Rust Tests took
6 min 45 s, 75 s under budget. Engine Budget found matching digests and
roughly 3–4% slower timings against the pinned reference, within budget.
The review page records the per-seed evidence and the similar pre-split
gap. Leave the prepare helper and inactive large-set partitioning for
work that reaches those areas. No new Task clears the bar.
