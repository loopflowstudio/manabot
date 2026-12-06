# Scene Architecture & Imperfect-Information Search

Flat `v11` policies trained with `tla-v3` play strong TLA Limited Magic, but they hit two walls: they can't read an unseen card from a brand-new set without training on its ID, and raw policy sampling still makes avoidable tactical blunders in complex combat and removal spots. In early December 2026, we ran three coordinated batches—**Scene**, **Search**, and **Belief**—to break through both walls.

## The three big takeaways

1. **Scene works zero-shot on unseen sets—and rotary Transformer is the right program encoder ([Scene Digest](/reports/digest_scene_architecture)).**
   - Across `tla_scene_scale` and `tla_scene_encoder_2x2`, the packed rotary Transformer edged the packed GRU on TLA (`52.25%` and `51.76%` at u300) and zero-shot on **completely unseen Foundations decks** (`52.54%` direct, `+2.34 pp` vs `native-v4`), while using **6× less peak VRAM** (`1.24–2.2 GiB` vs GRU's `13.48 GiB` spike) at `1.045×` step time.
   - **Surprise finding:** Adding explicit card frames helped the GRU (`+4.30 pp` on FDN) but *hurt* the Transformer (`-5.27 pp` on FDN, `-7.81 pp` on TLA seed 73701). We flipped the default to **rotary Transformer with `card_frames=False`**.
   - **Open blocker:** Eager Scene BF16 critic drift at `w160l8+` (`MTG-744`) currently blocks `torch.compile` and wide `w384l8` Scene runs.

2. **One hyperparameter—loosening mirror search `beta` from `1.0` to `0.02`—beat every complex tree variant ([Search Digest](/reports/digest_search)).**
   - In `search_beta_and_heuristic`, loosening `beta` won all four 32-deal duels (`57.8–70.3%` at matched latency) and lifted `w384` against `native-v4` from **56.2% raw** (and `58.1%` old `beta=1.0` search) to **68.8%** at `flat32` (`+12.5 pp`) and **73.7%** at `flat224` (`+17.3 pp`). Academy's `Quick` and `Thorough` presets now ship `beta=0.02`.
   - Meanwhile, **multi-ply mirror trees (even at `beta=0.02`), Jace S2 selective search, top-2 pruning, belief pooling, adaptive world budgets, and stratified hand sampling** all lost to or failed to pay off against simple loose-beta flat rollouts. Until the value head is dramatically sharper on contested mid-game boards, diverse flat rollouts beat shallow critic trees.

3. **Live-trained belief models already beat static decklist priors ([Belief Digest](/reports/digest_belief_modeling)).**
   - Co-training `OpponentDeckHypothesizer` purely from live closed-decklist play beat full-corpus `EM (64)` by **0.0754 NLL** across all 21 reveal buckets without touching an external corpus (`deck_belief`).
   - Conditional hand belief cut hidden-hand NLL by **0.2367 nats/card** vs physical priors, with signal concentrated **after turn 6** when held cards reveal instants and tricks (`hand_belief`).

## What's next (the convergence)

Each of the three tracks is now ready to connect into the next generation of Manabot:

1. **Close `MTG-744`** (BF16 critic parity on `w160l8+` Scene) so we can train `w384l8` rotary-Transformer Scene across multiple sets (TLA + FDN + VOW + FRA) at full compiled speed.
2. **Wire closed-decklist deck + hand belief into loose-beta flat mirror search** so test-time search works in real closed-decklist play, not just open-decklist test beds.
3. **Improve mid-game critic calibration** (tracked via the Real-Game Value Lens) — that's the explicit unlock trigger for revisiting multi-ply critic trees.
