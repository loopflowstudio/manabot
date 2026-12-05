# Round 3 review (Fable)

**Verdict: not 1a.** Build Piece 1A and a redesigned Lever A first. As written, both levers have a mechanism bug and Wave 1 cannot resolve the effects it is screening for.

## 1. Strongest and flawed

**Strongest**
- H2H is the judge, and the lens only explains.
- Piece 1A ports the one Dec 1 measurement that separated V error from luck.
- The 80/20 fresh mix and terminal horizon apply the snapshot report's own recommendation.

**Piece 1C is biased.** Split-half GapMSE needs independent halves. CRN siblings share a library order, so `cov(p_A, p_B) > 0` and shared draw luck lands in "gap". K=2 is one game against one game. Use progress-aligned error online and leave GapMSE to 1A.

**Piece 1B is not a 1–2 minute job.** Proving a ≥20 pp move gap takes about 100 paired rollouts per board, and the gap depends on the continuation policy, so the bank goes stale as arms diverge. Keep missed lethal only, where the engine supplies ground truth.

**Piece 2 mixes two estimators.** CRN lowers variance of sibling differences but raises variance of the sibling mean, which is the V target. Shared decks for action contrast and independent shuffles for V targets are different arms.

**Piece 2 aims where V is already best.** Late game is 46% of decisions, with Brier 0.108, and 0.025 in the last decile. The Dec 1 weakness is contested T2–7 (r = 0.426). `turn >= 6 or life <= 10` oversamples the solved region, so decision 3b is the main experiment, not a fifth arm.

**Piece 3's "full-strength gradient on saturated habits" is the failure the damped rule exists to prevent.** It is unclipped and outside `collection_kl` and tau. With N=4–8, paired-difference SE is about 0.2, so non-lethal labels are near coin flips.

## 2. Hidden traps

- **Root targets are a rounding error.** `replace_root_targets` writes the sibling mean to root rows only. Other restart rows get `value_lambda=0.8` on the decision clock, about five decisions of outcome signal. At roughly 90 games per update that is about 10 sharpened rows in 16,384.
- **The filter then biases those rows.** Under `filter_scope="actor_critic"` the critic trains only on retained rows (`damped_policy.py:285`). A unanimous K=4 group has RLOO advantage exactly 0, below `min_advantage`, so it is dropped. V sees roots only when siblings disagree: a true 90% state trains toward about 71%. That deepens the existing +9.5 pp underconfidence when ahead, and CRN makes unanimity more common.
- **Grouped siblings do not fork.** `next_episode` rejects `forced_first_action` (`snapshots.py:332`), so siblings sample the root action. On a 99.9% habit all K pick the same move and RLOO is continuation noise. It cancels only if siblings share a minibatch (256 rows, Adam steps between).
- **`critic_residual` priority with a fixed hidden hand.** `shuffle_libraries` keeps the opponent's hand. The largest residuals are the irreducible hidden-hand misses, so PLR replays extreme hands and V memorises them. Prioritise on something observable or sample uniformly.
- **One forced action is not an attack.** Attackers look per-decision (1,677 `declare_attacker` rows in 64 games). Forcing one and continuing on the no-attack habit never realises lethal, so the label says the good move is no better.
- **Sidecar cost is off by about 10×.** 16–32 roots × 2 × N=4–8 is 128–512 continuation games against about 90 fresh ones per update.
- **Warm Adam.** Second moments come from the parent's gradient mix; a sparse, large BCE stream is mis-scaled at first. Fork from 2a only; 2b changes the pool and confounds everything. Score raw weights, since EMA 0.999 over 200 updates is still about 82% parent.
- **Power.** 512 games gives SE 2.2 pp. The snapshot arms lost by 3–5 pp, and tau-x2 seeds differed by about 3 pp. A single-seed 2×2 cannot see the interaction, or most main effects.

## 3. Cut, reorder, redesign

1. **Cut** the combined arm, Piece 1B's sharp-combat bank, 1C's GapMSE, and Piece 4 until something wins.
2. **Step 0:** run 1A on the w384l8 parent, split by progress decile. If late GapRMSE is already small, the late-restart premise is dead for USD 0.
3. **Redesign Lever A:** independent shuffles, uniform bank draw, outcome targets on every restart row via `value_lambda=1`, critic trained on unanimous roots too, and contested midgame roots chosen by an observable filter.
4. **Wave 1:** control ×2 seeds (the noise floor), late restarts, midgame restarts. Pool H2H over u100/u150/u200 against control.
5. **Lever B later**, as forced whole-declaration lethal lines, soft labels, inside the damped objective.
