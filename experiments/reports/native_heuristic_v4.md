# Native heuristic v4 on TLA trophy decks

Can a viewer-safe native heuristic beat sampled `w160l8` on held-out TLA trophy deals? The target is a score above 50% over 160 four-leg deals (640 games) with closed decklists, counting a draw as half a win. A score of 50% or less refutes the prediction, and any invalid game leaves the acceptance check incomplete. The performance targets on the M4 Max are a mean selector time below 50 µs, a maximum below 1 ms, and 128 self-play games in under 5 seconds. All scoring runs locally with a USD 0 rental cap.
