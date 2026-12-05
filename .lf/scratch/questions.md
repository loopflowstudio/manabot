# MTG-787 Open Questions & Assumptions

## Settled Direction (2026-12-05)

- **Vision B** (Factored Format × Archetype Model & Cell-Gated Curriculum) is the target architecture ([explore.page.html](explore.page.html)).
- **B1 vs B2:** Build both in `E0` (`K`-prototype mixture and factored `Color-Profile × Macro-Strategy`), with the explicit goal of getting `B2` to perform as well as `B1`.
- **Sequencing:** Invest first in getting archetype factoring strong via the closed-decklist deck predictor (`E0`, offline and/or from RL streams), and run a relatively simple deterministic curriculum schedule first (`E1–E3`) before building automated learning-progress / competency-gated expansion.

## Open Threads

1. **Multi-set seat pairing default:** Assumed `same_group_prob = 1.0` (matched-format `VOW vs VOW`, `TLA vs TLA`) as the reversible default for Limited realism and clean per-format deck belief. Open to ablating `0.8` or `0.0` (cross-set) if cross-set matchup diversity helps generalization (note `fra_vow_curriculum/uniform-4set@40902` provides an early `u400` independent-draw benchmark).
2. **E2 intra-set target set:** Assumed `TLA` (the hardest, most mechanic-dense set) for `E2` (`jace` nested pools `90 → 180 → full` vs color-pair ramp vs flat); `FDN` is the simpler core-set alternative.
3. **Live RL vs offline training for E0:** Offline training on the 37,549 frozen 17Lands trophy decks (`FDN + VOW + FRA → zero-shot TLA`) is the fastest <$1 proof of B1/B2 factoring. Whether to also co-train B2 live on closed-decklist RL streams during `E1` (testing live gameplay-context transfer across sets) stays open until offline `E0` clears.
4. **B2 macro-strategy supervision:** Start with unsupervised `M = 8` macro prototypes factored cleanly from 5-color profile + auxiliary curve/type/land heads; if B2 lags B1 on `TLA` zero-shot NLL, test richer semantic card-role summaries (removal, combat tricks, cantrips, ramp, synergy payoffs) or increasing `M` to `12–16`.
5. **Compute allocation with H-100 scheduler (`session_fbc7465573144668badf89cd5aa442f9`):** Pending response on pool/slot/budget scheduling for `E0` (~1–2h GPU) and `E1–E3` (`w384l8` multi-set screens).
