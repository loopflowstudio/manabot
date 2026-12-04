# Causal Policy-Grounded Belief Filtering (CPBF)

A new paradigm for hidden-information belief modeling, search, and play in Manabot — replacing the single-step static snapshot predictor `P(H | D, obs)` (`MTG-545` / `MTG-557`).

---

## 1. Core Thesis

### What is fundamentally broken in the `MTG-545` / `MTG-557` paradigm

`MTG-545` built `OpponentHandPredictor` (`ObjectEncoder` + sequential `HandHead`), and `MTG-557` compares six readout heads (`additive`, `no_obs`, `film`, `cross_attention`, `fisher`, `fisher + deck_attention`) inside the same static framing:

$$P_\theta(H_t \mid D, \text{obs}_t)$$

In the 1,200-game heuristic pilot (`experiments/reports/hand_belief.md`), **94% of the NLL gain over the physical deal survived observation shuffling** (`-0.2367` vs physical, only `-0.0138` vs shuffled), and **Turns 1–3 regressed** (`+0.0151` nats/card). Better heads inside `MTG-557` fix real engineering bugs (additive-before-`tanh` cancellation, unweighted zone pooling, missing `hidden_size`), **but they cannot escape four structural flaws baked into the paradigm itself**:

1. **Snapshot Sufficiency Is False in Magic.**
   Hidden-hand inference is a **causal filtering problem over public actions and non-actions**, not a perception problem over a single frame `obs_t`. A single Turn 4 board snapshot literally destroys the difference between:
   - missed a Turn 2 land drop then topdecked lands on Turns 3–4 (opponent likely holds 0 lands) vs. hit Turns 1–3 and missed Turn 4 (opponent holds 0 lands *now* with 0 draws since);
   - passed Turn 3 combat with `{1}{B}` open against an unblocked threat (strongly ruling out instant removal) vs. was tapped out;
   - kept a 7-card hand vs. mulliganed to 5 (different land-count and curve selection);
   - cards sitting in hand since Turn 0 (survived every play window) vs. a card drawn this turn (zero survival history).

2. **Inverse Black-Box Regression Throws Away Manabot's Two Greatest Assets.**
   Manabot already owns **(a) `managym`'s exact rules engine** and **(b) a strong neural playing policy $\pi_\phi$** (`ActorCritic`, e.g., `w64` or the live self-play policy trained on millions of decisions). Yet `MTG-545` / `MTG-557` asks a tiny 64-dim standalone `ObjectEncoder`, trained from scratch on 4,000 games of sparse hand labels, to **re-learn Magic backwards**: infer untapped colored mana capacity from raw permanent tokens, infer castability and legal targeting from card program GRUs, and invert opponent play rates from rare positive hits (a 1-of instant removal spell may appear in an open-mana Turn 3 spot only a handful of times in 4,000 games). Worse, when the opponent policy shifts (heuristic → `w64` → stronger self-play → human in Academy), a purely supervised inverse regressor silently goes stale.

3. **Pure Fisher Factorization Cannot Express Cross-Card Hand Structure (Especially Turns 1–3).**
   `FisherHead` (`manabot/backends/torch/hand_heads.py:249`, `manabot/belief/fisher.py`) models $P(H) \propto \prod_c \binom{a_c}{H_c}\exp(\phi_c(H_c))$ subject to $\sum_c H_c = h$. Because $\sum_c \phi_c(H_c)$ is **strictly additive across distinct card definitions**, conditional on $h$ cards interact only through slot competition. Even with `deck_attention=True` (which only contextualizes card $c$ against the *deck*, not against realized counts of other cards in $H$), Fisher **cannot represent**:
   - **Turn 0–3 mulligan land-count bands** across multiple land types ($H_{\text{Plains}} + H_{\text{Island}} \in \{2, 3, 4\}$ — the single largest departure from physical deals in Turns 1–3);
   - **Multi-card explaining-away** ("held up `{1}{U}` → holds *at least one* of {Counterspell, Bounce, Flash creature}, negatively correlated with holding all three");
   - **Multi-modal plans** ("2-land aggro keep" vs. "4-land control keep", rather than their blurry average).

4. **Disconnected Belief, Deck, Search, and Policy Stack.**
   Right now the repo has **four separate, incompatible hidden-information systems**:
   - `BeliefTracker` + `PossibleWorldSpace` (`manabot/belief/tracker.py`, `likelihood.py`): exact Bayesian policy-likelihood filtering, but enumerates every multiset ($\binom{33}{7} \approx 4.2\text{M}$ hands — intractable beyond tiny decks).
   - `AutoregressiveBeliefSampler` + fixed-vocab `BeliefEncodingSchema` (`manabot/backends/torch/belief.py`, `manabot/belief/encoding.py`): fixed card-ID vocab, unused in self-play and rejected by PUCT/local search (`puct.py:183`, `local_update.py:105`).
   - `OpponentDeckHypothesizer` (`manabot/backends/torch/deck_hypothesis.py`): owns its own `DeckGameplayContext` event GRU (`deck_gameplay.py`) and guesses $D$ without behavioral hand feedback.
   - `OpponentHandPredictor` (`manabot/backends/torch/hand_prediction.py`): ignores `DeckGameplayContext`, runs only as a one-shot flat-MC root sampler (`deck_worlds.py:81`), and leaves `ActorCritic` blind to beliefs both in fast play and inside search rollouts.

---

### The Replacement Paradigm: **Causal Policy-Grounded Belief Filtering (CPBF)**

Stop trying to regress $H_t$ directly from a static board snapshot. Instead, treat hidden-hand inference as **amortized sequential Bayesian filtering grounded in the rules engine and the playing policy**, with four interlocking ideas:

1. **Rules-Grounded Public Opportunity Windows (in Rust `managym`):**
   Replace single-frame board pooling and the leaky `DecisionMemory` (`decision_memory.rs:879`) with a 100% viewer-safe stream of `PublicWindow` records (mulligans, public commitments, public opportunity passes, draws, scries) paired with **exact Rust public counterfactual playability features** $\kappa(w_k, c)$ (could card $c$ be played as a land, paid by opponent's public untapped mana colors, cast at this step's timing, and find a public target at window $w_k$?).
2. **Exact Draw-Dilution Survival Filter + 3-Group Latent-Mixture Fisher Posterior:**
   Track per-card survival log-odds $S^{(m)}_{t,c}$ across public windows with an **exact, semigroup-consistent draw-dilution transport law** whenever the opponent draws hidden cards, feeding an exact **3-Group (`LAND` / `INSTANT_SPEED` / `PROACTIVE`) Latent-Mixture Fisher** posterior. This preserves Fisher's exact multiset NLL, $O(1)$-neural-pass sampling, and exact closed-form marginals while capturing Turn 0–3 land bands, explaining-away, and multi-modal hand plans at **zero asymptotic DP overhead**.
3. **Dual Training Signal — Counterfactual Policy-Likelihood Distillation + Exact Multiset NLL:**
   Don't force the filter to rediscover Magic from sparse hand labels alone. During training extraction from completed games, evaluate the behavior policy $\pi_\phi$ on lightweight counterfactual single-card swaps at key public windows (including Turn 0 mulligan keeps!) to produce dense, low-variance **log-likelihood ratio targets** $r^\star_{k,c}$, trained jointly with exact Mixture-Fisher multiset NLL.
4. **Two-Speed Runtime Coupling (Fast Filter for Play/Policy, Exact Same-Turn Policy Importance Refinement for Search):**
   - **Fast play / RL / search leaves (< 1 ms):** Run the incremental causal filter to emit exact closed-form marginals and lift features as **first-class opponent-belief tokens** inside `ActorCritic`'s `GameObjectAttention` (reusing `SemanticCardEncoder` definitions — no `CardDefId` embedding tables).
   - **High-stakes search (5–15 ms):** Sample $W$ `(deck, hand)` proposals from the filter (with exact Mixture-Fisher proposal density $q_\theta$) and apply **Same-Turn Policy Importance Refinement (ST-PIR)**: reconstruct exact hands at earlier windows since the opponent's last draw step deterministically, score one batched forward of $\pi_\phi$, and reweight worlds (and closed decks!) by exact self-normalized importance weights with zero double-counting.

---

## 2. Mechanism & Math

### 2.1 Public Opportunity Windows & Viewer-Safe Counterfactual Playability

At every game transition, `managym` appends a `PublicWindow` $w_k$ strictly from **public state transitions** — never inspecting `space.actions.len()`, `skip_trivial`, or opponent private zones:

- **`MulliganKeep` ($w_0$):** opponent mulligan count $m_{\text{mull}} \in \mathbb{Z}_{\ge 0}$, play/draw bit, kept hand size $h_0$.
- **`PublicCommit`:** opponent played a land, cast a spell (definition ID, mana spent, targets), activated a public permanent ability, declared attackers/blockers, discarded, or resolved scry/surveil (public counts `top`, `bottom`).
- **`PublicPass`:** emitted whenever the opponent passes priority at a publicly significant boundary while `opp_hand_size > 0`:
  1. End of opponent Main 1 or Main 2 (recording `land_drop_available: bool`, `spells_cast_phase`, `opp_public_mana`),
  2. Combat Declare Attackers / Declare Blockers pass when `opp_public_mana.total > 0`,
  3. Response to a non-empty stack when `opp_public_mana.total > 0`,
  4. End of viewer's turn pass when `opp_public_mana.total > 0`.
- **`HiddenDraw`:** opponent drew $d_k \ge 1$ hidden cards (recording pre-draw hidden hand size $h_{k^-}$ and whether the top card was publicly scried to top).

Each `PublicWindow` stores a compact public context snapshot: turn number, step/phase, active seat, stack top MV/controller, life totals, board summary counts, `land_drop_available`, opponent's public untapped mana capacity `ManaProfile(W, U, B, R, G, C, any, total)` (derived solely from face-up untapped permanents with mana abilities), and a 32-bit `public_target_mask` (whether public permanents/stack satisfy standard target predicates: viewer creature, opponent creature, attacking creature, tapped creature, artifact/enchantment, spell on stack, etc.).

Given any candidate card definition $c$ (its printed types, mana cost, timing/flash, primary target class), Rust computes an **exact public counterfactual playability vector** $\kappa(w_k, c) \in \mathbb{R}^{F_\kappa}$:

- $\kappa_{\text{land}} = \mathbb{1}[c \text{ is Land} \land w_k = \text{OppMainPass} \land \text{land\_drop\_available}]$
- $\kappa_{\text{mana}} = \mathbb{1}[\text{ManaProfile}(w_k) \text{ can pay } \text{cost}(c)]$ (exact color-feasible check!)
- $\kappa_{\text{excess}} = \log(1 + \max(0, \text{total\_mana}(w_k) - \text{MV}(c)))$
- $\kappa_{\text{timing}} = \mathbb{1}[c \text{ is Instant/Flash} \lor (w_k \in \text{OppMain} \land \text{stack\_empty})]$
- $\kappa_{\text{target}} = \mathbb{1}[\text{target\_class}(c) \subseteq \text{public\_target\_mask}(w_k)]$
- $\kappa_{\text{playable}} = \max(\kappa_{\text{land}}, \kappa_{\text{mana}} \cdot \kappa_{\text{timing}} \cdot \kappa_{\text{target}})$
- $\kappa_{\text{held\_open}} = \mathbb{1}[c \text{ is Instant/Flash} \land \kappa_{\text{mana}} \land w_k = \text{OppMain2Pass} \land \text{mana\_left}(w_k) \ge \text{MV}(c)]$ (positive signal when opponent deliberately left mana open!)

**Important invariant:** $\kappa(w_k, c)$ is a *feature*, never a hard zero-mask. Alternate costs (convoke, foretell, cost reductions) remain representable through a small unmasked residual gate, while `managym`'s authoritative `HiddenHandConstraints` continues to own every hard constraint.

---

### 2.2 Causal Survival-Dilution Filter (Exact Transport Over Hidden Draws)

The filter maintains $M$ latent belief modes ($M = 8$), each holding:
- a mode latent state $z^{(m)}_k \in \mathbb{R}^{D_z}$ ($D_z = 32$) and mode log-weight $e^{(m)}_k \in \mathbb{R}$,
- per-card accumulated log-survival scores $S^{(m)}_{k, c} \in \mathbb{R}$ over the active candidate set $c \in \{1, \dots, Q\}$.

Initialization at $k = 0$ (`MulliganKeep`): $S^{(m)}_{0, c} = 0$, $e^{(m)}_0 = 0$, $z^{(m)}_0 = \text{init}_m(m_{\text{mull}}, h_0, \text{play\_draw})$.

At each subsequent window $w_k$:

1. **Opportunity Window Update (`PublicPass` or `PublicCommit`):**
   Encode the window $u_k = \text{WindowEnc}(w_k) \in \mathbb{R}^D$ (using `SemanticCardEncoder` for any played card definition). For each mode $m$ and candidate card $c$ with definition embedding $v_c \in \mathbb{R}^D$:
   $$\Delta s^{(m)}_{k, c} = \kappa_{\text{playable}}(w_k, c)\cdot g^{\text{play}}_\theta(v_c, u_k, \kappa(w_k, c), z^{(m)}_{k-1}) + \alpha_{\text{res}} \cdot g^{\text{res}}_\theta(v_c, u_k, \kappa(w_k, c), z^{(m)}_{k-1})$$
   with $\alpha_{\text{res}}$ small/zero-initialized so **unplayable cards start with exact zero update** ($\Delta s = 0$ for a 5-drop on Turn 2 or a blue spell with 0 Islands!). Accumulate:
   $$S^{(m)}_{k, c} = S^{(m)}_{k-1, c} + \Delta s^{(m)}_{k, c}.$$
   Update mode state and mode evidence (capturing **explaining-away** when a played card $c^\star$ resolves an earlier open-mana hold!):
   $$z^{(m)}_k = \text{GRUCell}(z^{(m)}_{k-1}, [u_k, \bar{s}^{(m)}_k]), \qquad e^{(m)}_k = e^{(m)}_{k-1} + \Delta e^{(m)}_\theta(u_k, z^{(m)}_k, S^{(m)}_{k-1, c^\star}).$$
   (When $w_k$ is a public play of card $c^\star$, passing $S^{(m)}_{k-1, c^\star}$ into $\Delta e^{(m)}$ directly rewards the mode(s) that predicted $c^\star$ and explains away competing modes!)

2. **Hidden Draw Transport (`HiddenDraw` of $d \ge 1$ cards from pre-draw hidden hand size $h \ge 0$):**
   The $h$ cards already in hand carry survival odds $e^{S^{(m)}_{k^-, c}}$; the $d$ freshly drawn cards enter from the library with draw prior $S^{\text{draw}}_{k, c}$ ($= 0$ for a blind draw; learned $\Delta s_{\text{scry}}(w_k, c)$ if preceded by opponent scrying to top). Moment-matching the mixture of old and newly drawn slots gives the **exact, parameter-free transport law**:
   $$S^{(m)}_{k^+, c} = \operatorname{logaddexp}\!\left(\log\frac{h}{h + d} + S^{(m)}_{k^-, c},\;\; \log\frac{d}{h + d} + S^{\text{draw}}_{k, c}\right).$$
   Check its boundary behavior:
   - **Associative semigroup:** drawing $d = 2$ cards at once is mathematically identical to drawing $1$ card twice ($\frac{h+1}{h+2}(\frac{h}{h+1} w_0 + \frac{1}{h+1}) + \frac{1}{h+2} = \frac{h}{h+2} w_0 + \frac{2}{h+2}$).
   - **Hellbent reset ($h = 0$):** $S^+ = S^{\text{draw}} = 0$ — automatically reverts to the exact physical deal on a fresh topdeck.
   - **Untested invariance ($S^- = 0$):** stays $0$ across arbitrary draws.
   - **Missed land drop recovery:** if Turn 3 missed land drop drove $S_{\text{land}} = -5.0$ at $h = 4$ ($e^{-5} \approx 0.007$), a Turn 4 draw ($h: 4 \to 5$) cleanly rebounds $e^{S^+}$ to $\frac{4}{5}(0.007) + \frac{1}{5}(1) = 0.205$, preserving memory that the 4 old cards aren't lands while allowing the new draw to be one.

Because $S^{(m)}_{t, c}$ is computed per card definition $c \in \{1, \dots, Q\}$ (over the union of candidate definitions across proposed decks), there is **no global 64-dim RNN bottleneck** across the card vocabulary.

---

### 2.3 Exact 3-Group Latent-Mixture Fisher Posterior

At root time $t$, partition every candidate card $c \in D$ into **three disjoint structural groups** determined purely from printed card types/keywords:
- $\mathcal{L}$: **Lands**
- $\mathcal{I}$: **Instant-speed / Flash spells**
- $\mathcal{P}$: **Proactive (sorcery-speed) spells**

For each mode $m \in \{1, \dots, M\}$ with normalized weight $\pi_m = \operatorname{softmax}_m(e^{(m)}_t)$:
- Per-card copy potential combines the causal survival score with a zero-initialized copy-count refinement $\delta^{(m)}_c(j)$ (reading $v_c$, $S^{(m)}_{t, c}$, `counts = [deck, pool, known_hand, available, played]`, $h$, and $z^{(m)}_t$):
  $$\phi^{(m)}_c(0) = 0, \qquad \phi^{(m)}_c(k) = k \cdot S^{(m)}_{t, c} + \sum_{j=0}^{k-1} \delta^{(m)}_c(\min(j, 7)).$$
- Joint group-count potential $\psi^{(m)}(\ell, i)$ over all feasible $(\ell, i)$ with $\ell \ge 0, i \ge 0, \ell + i \le h$ (at most $\binom{h+2}{2} \le 36$ pairs for $h \le 7$; zero-initialized, conditioned on $z^{(m)}_t$, $m_{\text{mull}}$, $h$, and group pool totals $(A_{\mathcal{L}}, A_{\mathcal{I}}, A_{\mathcal{P}})$).

The joint probability of hidden multiset $H$ ($\sum_c H_c = h$, $\ell(H) = \sum_{c \in \mathcal{L}} H_c$, $i(H) = \sum_{c \in \mathcal{I}} H_c$) is:

$$P_\theta(H \mid D, \tau_{0:t}) = \sum_{m=1}^M \pi_m \cdot \frac{\exp\!\big(\psi^{(m)}(\ell(H), i(H))\big) \prod_{c=1}^C \binom{a_c}{H_c} \exp\!\big(\phi^{(m)}_c(H_c)\big)}{Z_m}.$$

**Why the 3-group split is mathematically free:**
Because $\mathcal{L}, \mathcal{I}, \mathcal{P}$ are disjoint, we run **three independent 1D Fisher DPs** (yielding $F^{\mathcal{L}}_m[\ell]$, $F^{\mathcal{I}}_m[i]$, $F^{\mathcal{P}}_m[p]$ for $\ell, i, p \in \{0, \dots, h\}$, total card iterations $= |\mathcal{L}| + |\mathcal{I}| + |\mathcal{P}| = C$, identical to plain Fisher!), and combine them in $O(h^2)$ ($\le 36$ terms):

$$\log Z_m = \operatorname{logsumexp}_{\ell \ge 0,\; i \ge 0,\; \ell + i \le h} \Big(F^{\mathcal{L}}_m[\ell] + F^{\mathcal{I}}_m[i] + F^{\mathcal{P}}_m[h - \ell - i] + \psi^{(m)}(\ell, i)\Big).$$

Verify every required operation:
1. **Exact physical deal at init:** At $\phi = 0, \psi = 0$, $\sum_{\ell+i \le h} \binom{A_{\mathcal{L}}}{\ell}\binom{A_{\mathcal{I}}}{i}\binom{A_{\mathcal{P}}}{h-\ell-i} = \binom{|U|}{h}$ by Vandermonde's identity.
2. **Exact, differentiable multiset NLL:**
   $$\mathcal{L}_{\text{NLL}}(H^\star) = -\operatorname{logsumexp}_{m=1}^M \Big(\log \pi_m + \psi^{(m)}(\ell^\star, i^\star) + \sum_c \big[\log\binom{a_c}{H^\star_c} + \phi^{(m)}_c(H^\star_c)\big] - \log Z_m\Big).$$
3. **Exact $O(1)$-neural-pass joint sampling:**
   Sample $m \sim \text{Categorical}(\pi)$; sample $(\ell, i)$ from the $\le 36$-entry softmax table $P(\ell, i \mid m)$ and set $p = h - \ell - i$; independently run 1D backward Fisher sampling on $(\mathcal{L}, \ell)$, $(\mathcal{I}, i)$, and $(\mathcal{P}, p)$. **Zero neural passes per draw.**
4. **Exact closed-form marginals & threat queries (zero Monte Carlo noise):**
   One 1D backward DP table $B^{\mathcal{G}}_m[c, s]$ per group yields exact $P(H_c = k) = \sum_m \pi_m \sum_{g \ge k} P_m(g) P^{\mathcal{G}}_m(H_c = k \mid g)$, exact $\mathbb{E}[H_c]$, and exact instant-threat probability $P(i \ge 1) = 1 - \sum_m \pi_m P_m(i = 0)$.
5. **Cross-card correlation expressivity:**
   - **Turns 0–3 mulligan land bands** ($\ell \in \{2, 3, 4\}$ across all land types) live directly in $\psi^{(m)}(\ell, i)$.
   - **Open-mana explaining-away** ($i \ge 1$ vs. $i = 0$ across all instant-speed cards) lives directly in $\psi^{(m)}(\ell, i)$ and the $M$ modes.
   - **Multi-modal plans & color-pair correlations** (e.g., flooded/color-screwed vs. curved) live across the $M = 8$ mixture components.

---

### 2.4 Dual Training Objective: Exact NLL + Counterfactual Policy-Likelihood Distillation

Pure supervised hand NLL gives at most $h_t$ sparse discrete labels per root and has low SNR on Turns 0–3 and rare instant-speed cards. During offline/journal trajectory extraction on completed games, we already replay each game with the true deck and already have the behavior policy $\pi_\phi$ (e.g., `w64`, the EMA self-play policy, or the heuristic).

At $K_w$ selected opponent public windows per game (always including $w_0$ `MulliganKeep` plus 3–4 gameplay passes/commits):
- **Gameplay window $w_k$:** Sample up to $K_{\text{cf}} = 8$ candidate unseen cards $c \in D$ with $\kappa_{\text{playable}}(w_k, c) = 1$. Using `managym`'s existing `hypothesize_decklist` + `materialize_sampled_hand` on the replayed `Env`, construct two valid opponent hands differing only by the presence/absence of 1 copy of $c$ (keeping any card played at $w_k$ pinned in both): $H^{(+c)}$ and $H^{(-c)}$. Evaluate $\pi_\phi$ in **one batched forward pass** to compute the exact policy log-likelihood ratio of the observed public commitment $a_k^{\text{pub}}$:
  $$r^\star_{k, c} = \operatorname{clip}\!\left(\log \frac{\pi_\phi(a_k^{\text{pub}} \mid s_k, H_k^{(+c)}) + \epsilon}{\pi_\phi(a_k^{\text{pub}} \mid s_k, H_k^{(-c)}) + \epsilon},\; -6,\; +6\right), \qquad \epsilon = 10^{-3}.$$
- **Turn 0 Mulligan window $w_0$:** For $\ell \in \{0, \dots, 7\}$, sample 1–2 matched opening hands with $\ell$ lands and evaluate $\log \pi_\phi(\text{Keep} \mid s_0, H_0^{(\ell)})$ (centered at the physical mean) as target $r^\star_{\text{mull}}(\ell)$ for $\psi_{\text{land}}(\ell)$!

Train the CPBF model end-to-end over full game window trajectories (BPTT over the lightweight $T \le 60$ public windows — **not** over full `ObjectEncoder` board tensors!) with:

$$\mathcal{L}(\theta) = \underbrace{\frac{1}{\sum_r h_r} \sum_{r} \mathcal{L}_{\text{NLL}}(H^\star_r \mid D, \tau_{0:t_r})}_{\text{exact joint calibration over full game}} + \lambda_{\text{cf}} \underbrace{\frac{1}{|P_{\text{cf}}|} \sum_{(k, c) \in P_{\text{cf}}} \operatorname{Huber}\!\left(\overline{\Delta s}_{k, c},\; r^\star_{k, c}\right)}_{\text{dense counterfactual hazard distillation}} + \lambda_{\text{mull}} \underbrace{\operatorname{MSE}\!\left(\bar{\psi}_0(\ell),\; r^\star_{\text{mull}}(\ell)\right)}_{\text{Turn 0–3 mulligan land prior}}$$

where $\overline{\Delta s}_{k, c} = \sum_m \pi_{k-1, m} \Delta s^{(m)}_{k, c}$.

**Why this extracts genuine board & behavioral signal (including Turns 1–3):**
- **Turns 0–3** get direct, noiseless supervision on every single game from `MulliganKeep` ($\psi_0(\ell)$) plus every early main-phase pass and missed land drop ($r^\star_{k,c}$).
- **Rare cards & open-mana spots** get dense continuous supervision even in games where the opponent did not hold that card — raising per-game SNR by an order of magnitude.
- **Exact NLL** keeps the full joint multiset distribution, mixture modes, and draw-dilution strictly calibrated to true empirical hands (correcting any single-card-swap independence bias in $r^\star$).
- **Policy tracking:** During self-play, as $\pi_\phi$ evolves (e.g., learning to bluff or hold up tricks), counterfactual targets from the current EMA policy automatically shift the filter to match the new opponent strategy.

---

### 2.5 Search-Time Exact Same-Turn Policy Importance Refinement (ST-PIR)

At high-stakes search roots (`deck_worlds.py`, `puct.py`, `local_update.py`), we can eliminate residual amortized error — **and adapt zero-shot to a foreign opponent policy $\pi_{\text{opp}}$** — without full-game particle degeneracy.

Exploit a physical fact of Magic: **between the opponent's last hidden draw ($t_0$, normally their Draw Step on the current turn) and current time $t$, the opponent drew zero hidden cards.** Every card they publicly played or discarded in $(t_0, t]$, call it $P_{t_0:t}$, was deterministically in their hand at $t_0$. Therefore, for any hypothesized current hand $H_t^{(i)}$, the exact hand at any earlier window $k \in [t_0, t)$ is deterministically:

$$H_k^{(i)} = H_t^{(i)} + P_{k:t}.$$

Given $W$ proposals $\{(D^{(i)}, H_t^{(i)})\}_{i=1}^W$ drawn from `DeckBelief` + CPBF $q_\theta(\cdot \mid D^{(i)}, \tau_{0:t})$ (typically $W = 16\text{–}32$), and 1–3 lightweight Rust `rollback_snapshot`s retained since $t_0$:
1. Evaluate $\pi_{\text{opp}}^{\epsilon}(a_k^{\text{pub}} \mid s_k, H_k^{(i)})$ (with defensive smoothing $\pi_\epsilon = (1 - \epsilon)\pi + \epsilon/|A|$ matching `BeliefTracker`) across all $W$ worlds in **one batched forward pass** (~2–5 ms).
2. Compute exact **self-normalized importance weights** (cancelling the amortized proposal on $[t_0, t)$ with **zero double-counting**!):

$$\log \tilde{w}_i = \log w_{\text{deck}}^{(i)} + \log q_\theta(H_{t_0}^{(i)} \mid D^{(i)}, \tau_{0:t_0}) + \sum_{k=t_0}^{t-1} \log \pi_{\text{opp}}^{\epsilon}(a_k^{\text{pub}} \mid s_k, H_k^{(i)}) - \log q_\theta(H_t^{(i)} \mid D^{(i)}, \tau_{0:t}).$$

This simultaneously (a) replaces the amortized local approximation on the current turn's critical passes with exact policy likelihoods, (b) stays high-ESS because $q_\theta$ already proposes near the posterior, and (c) **couples closed-deck weights $w_{\text{deck}}^{(i)}$ to behavioral hand likelihoods**!

---

## 3. Concrete Manabot Architecture

### 3.1 Rust / Python Boundary (`managym`)

All new engine state obeys the existing copy-on-write and viewer-safety contracts (`AGENTS.md`, `managym/src/agent/policy_history.rs`):

- **`managym/src/agent/public_windows.rs` (new):**
  - Stores `pub(crate) public_windows: Arc<Vec<PublicWindow>>` on `Game` (copy-on-write: `rollback_snapshot` and search clones are $O(1)$ pointer copies, identical to `policy_history`).
  - Appends `PublicWindow` records purely at public rule transitions (`on_mulligan_resolved`, `execute_public_commitment`, `on_step_end` / public priority boundary checks, `CardDrawn`, `ScryResolved`). **Zero reads of `space.actions.len()` or `skip_trivial`.**
  - Computes `ManaProfile` (8 `u8` color/total capacities from face-up untapped mana sources) and `public_target_mask: u32` in one linear scan of battlefield/stack (< 2 µs).
- **Exact public playability helper (`managym/src/agent/public_windows.rs` + PyO3 binding):**
  - `Env.public_windows(viewer) -> PublicWindowSnapshot` (immutable struct/NumPy arrays: `[W, ...]` window fields + `window_revision`).
  - `managym.window_playability(snapshot, definition_ids: np.ndarray[Q]) -> np.ndarray[W, Q, F_kappa]`: reuses `managym/src/flow/mana/` color-payment feasibility and catalog card characteristics in Rust (< 20 µs for $W=40, Q=31$).
- **Batched hand materialization (`managym/src/agent/env.rs`):**
  - Add `Env.materialize_sampled_hands(viewer, constraints_json, hands, seeds)` to avoid per-world JSON re-validation in `deck_worlds.py:96-130`.
  - **Zero new privileged hand-editing APIs** are required for training-time counterfactual distillation: completed-game replay already uses `hypothesize_decklist` + `materialize_sampled_hand` (`hand_trajectories.py:102-115`).

### 3.2 Shared Domain Layer (`manabot/belief/` — NumPy Only, Framework-Free)

- **`manabot/belief/group_fisher.py`** (supersedes `manabot/belief/fisher.py`):
  - Pure float64 NumPy implementation of 3-group Hierarchical Mixture-Fisher: `card_groups(definition_ids)`, `log_partition`, `multiset_nll`, `draw_multisets`, `exact_marginals` (forward-backward DP), and `dilute_survival`.
- **`manabot/belief/causal_belief.py`**:
  - Data types: `PublicWindowInputs`, `CausalFilterState` (per-game incremental `(S [M, Q], log_pi [M], z [M, D_z], cursor: int)`), `BeliefMarginals` (`definition_ids [Q]`, `p_present [Q]`, `expected_count [Q]`, `log_lift [Q]`, `survival [Q]`, `p_instant: float`, `expected_lands: float`, `entropy: float`).
  - `CausalHandBelief` implementing the `HandBelief` protocol (`sample` + `marginals` + incremental `advance(env)`).
- **`manabot/belief/counterfactual_targets.py`**:
  - Single shared closed-game journal replay pass serving **both** `deck_belief` and `hand_belief` (eliminating the duplicate ~8 s/update replay in `self_play.py`).
  - Extracts full `PublicWindowSnapshot` sequences, stratified root hand targets $H^\star_r$, and batched counterfactual policy targets $(r^\star_{k, c}, r^\star_{\text{mull}})$ using the active behavior policy (`BackendPolicy` or heuristic).
- **Checkpoint contract:** Internal `causal-belief/v1` safetensors container (off `PUBLIC_MODULES` per `docs/belief-and-memory.md`), binding card-program token vocabulary and definition keys cleanly (never raw `CardDefId` weights).

### 3.3 Torch & MLX Story (`manabot/backends/{torch,mlx}/causal_belief.py`)

Both backends implement identical parameter names and math using flat `Linear` / `LayerNorm(eps=1e-5)` / explicit `GRUCell` primitives (matching `CrossAttention`'s portability discipline in `hand_heads.py:206`):

- **`CausalBeliefModel`**:
  - **Card encoder:** Reuses `SemanticCardEncoder` (`hidden_dim = 64`), with cached `[catalog + 1, 64]` program table at inference — zero per-step GRU cost over card text.
  - **Window encoder & hazard net:** Small MLP + `GRUCell` ($D_z = 32$, $M = 8$ modes). Incremental cost per new public window: **~0.15 ms on CPU** (no 50-object quadratic board attention!).
  - **3-Group Mixture-Fisher head:** Differentiable 1D DP in Torch and MLX (~35 lines of pure tensor ops, batch dimension `[B, M]`, $C \le 31$, $h \le 7$).
  - **Full Torch ↔ MLX parity** tested on forward NLL, exact marginals, and deterministic seeded sampling (`max |Δ log p| < 1e-4`).

### 3.4 Search & Policy Integration

1. **Unified Deck + Hand Belief (Closed & Open Decklists):**
   - `OpponentDeckHypothesizer` drops its separate `GameplayContextEncoder` and consumes the shared `CausalFilterState` (`z^{(1..M)}_t` and format-level survival summary `S_{t, \cdot}`), so missed land drops and held-up mana improve *both* deck proposals and hand draws.
   - `deck_worlds.py` (`hypothesized_worlds`, `closed_flat_mc_scores`) and a thin open-decklist counterpart share one `CausalHandBelief` path, with opt-in `refine_same_turn: bool` enabling **ST-PIR** using same-turn `rollback_snapshot`s and the search policy $\pi_\phi$.
2. **First-Class Belief Tokens inside `ActorCritic` (Stage 2, after Search Elo gate):**
   - Extend `Prepared` (`manabot/policy/prepare.py`) with optional `OpponentBeliefTokens`:
     - Top-$K_b$ ($K_b = 8$) opponent cards ranked by `max(known_count, p_present * (1 + |log_lift|))`: each row carries its `definition_row` (read from `SemanticCardEncoder`'s shared `definitions` table!) + 5 scalars `[p_present, expected_count, known_count, log_lift, survival]`, appended as live object tokens (`is_agent = False`, dedicated `OPPONENT_BELIEF` type projection) inside `GameObjectAttention`.
     - One global belief summary token (`[expected_lands / 7, p_instant, entropy / 10, hidden_size / 7]`).
     - Revealed cards (`known_hand`) enter through the **exact same channel** (`p_present = 1.0`, `known_count >= 1`), unifying revealed cards, predicted beliefs, and Academy counterfactual clamps (`p(Counterspell) = 0.5`).
   - Inside `puct.py` / `local_update.py`, lift the `belief_count_buckets` rejection: each determinized branch steps the viewer's lightweight `CausalFilterState` (0.15 ms/window) so leaf critics $V_\phi(s, b_s)$ evaluate under **public belief**, not oracle determinized hands.
   - In `self_play.py`, train `ActorCritic` with detached `OpponentBeliefTokens` and `belief_dropout = 0.2` (so the same checkpoint plays cleanly with or without a live belief filter).

### 3.5 What Existing Code Gets Deleted or Replaced

| Existing module / path | Fate |
| --- | --- |
| `manabot/backends/{torch,mlx}/hand_heads.py` (`HandHead`, `FilmHead`, `CrossAttention`, `FisherHead`) | **Delete** — replaced by `causal_belief.py` + 3-group Mixture-Fisher |
| `manabot/backends/{torch,mlx}/hand_prediction.py` (`OpponentHandPredictor` + standalone `ObjectEncoder`) | **Delete** — replaced by `CausalBeliefModel` |
| `manabot/belief/fisher.py` | **Replace** with `manabot/belief/group_fisher.py` |
| `manabot/belief/deck_gameplay.py` (`DeckGameplayContext`) & `GameplayContextEncoder` in `deck_hypothesis.py` | **Delete** once `OpponentDeckHypothesizer` reads `PublicWindow` filter state |
| `manabot/backends/{torch,mlx}/belief.py` (`AutoregressiveBeliefSampler`) | **Delete** — superseded by `CausalBeliefModel` |
| `manabot/belief/encoding.py` (`BeliefEncodingSchema`) & `belief_count_buckets` / `belief_card_embedding` in `policy.py` | **Delete** — violated "never learn a `CardDefId`" and incompatible with closed decks; replaced by `OpponentBeliefTokens` |
| `managym/src/agent/decision_memory.rs` opponent-pass leak (`space.actions.len() <= 1`) | **Fix / Retire** once `PublicWindow` supersedes opponent decision history |
| `manabot/belief/tracker.py` & `PossibleWorldSpace` | **Keep (test oracle only)** — exact small-deck ground truth for verifying CPBF's Bayes updates |

---

## 4. Sharpest First Experiment

Before wiring `ActorCritic`, deleting `DeckGameplayContext`, or running a multi-arm bake-off, run **one fast, falsifiable local CPU experiment (`USD 0`, ~2–3 hours total)** on the exact same TLA closed-game corpus already used in `MTG-557` (4,000 `heuristic` + 4,000 `w64` training games; 256 held-out games per surface; 3 seeds per arm; paired game-level bootstrap 95% CIs).

### Arms (4 + 1 zero-training diagnostic)

| Arm | What it isolates |
| --- | --- |
| **A0 — Physical + Best Static Snapshot** | Exact hypergeometric deal + best single-step `P(H \| D, obs)` baseline (`cross_attention` or `fisher` from `MTG-557` on the exact same train/eval split) |
| **A1 — Static 3-Group Mixture-Fisher** | Joint factorization only (adds $\psi(\ell, i)$ + $M = 8$ modes on top of static snapshot, no `PublicWindow` filter, no counterfactual distillation) |
| **A2 — Causal Filter + 3-Group Mixture-Fisher (NLL only)** | Adds Rust `PublicWindow` + exact $\kappa(w_k, c)$ + exact draw-dilution transport, trained purely with multiset NLL |
| **A3 — Full CPBF (A2 + Counterfactual Policy Distillation)** | Adds batched $\pi_\phi$ counterfactual targets $r^\star_{k, c}$ (at 4 gameplay windows/game) + $r^\star_{\text{mull}}$ (at $w_0$) |
| **A3+ — Zero-Training ST-PIR Diagnostic** | Applies same-turn $\pi_{\text{test}}$ importance reweighting to A3 on held-out `w64` **and** cross-policy (`train=w64 → eval=heuristic` and reverse) to test zero-shot opponent-policy adaptation |

### Controls & Evaluation Slices

- **Shuffled-history control:** Swap `PublicWindow` sequences with a different game in the same turn bucket (keeping deck, pool, known cards, and hidden hand size fixed).
- **Slices (per surface and combined):**
  1. **Turns 1–3** (where `MTG-545` regressed `+0.0151`),
  2. **Missed-land-drop** (roots within 1 hidden draw of an opponent main-phase pass with `land_drop_available == true`),
  3. **Public color-screw** (turn $\ge 4$, opponent deck contains nonlands unpayable with battlefield mana),
  4. **Open-mana interaction** (viewer turn with opponent holding $\ge 2$ untapped lands after passing),
  5. **Turns 4–6** and **Turns 7+**,
  6. **Low-data sample efficiency** (500-game subset, testing A3 vs A2).

### Explicit Pass / Kill Criteria

1. **Turns 1–3 Breakthrough (Kill Gate):**
   **PASS** if A3 beats Physical Deal on Turns 1–3 by **$\le -0.050$ nats/hidden card** (95% CI upper bound $< -0.025$) on **both** `w64` and `heuristic`.
   **KILL** if Turns 1–3 stays worse than `-0.025` nats/card — proves the mulligan + early-window formulation is failing to capture early-game structure.
2. **Genuine Behavioral Signal vs. Survivorship (Kill Gate):**
   **PASS** if `A3 − Shuffled-History` is **$\le -0.080$ nats/hidden card overall** ($\ge 6\times$ `MTG-545`'s `-0.0138`) **and** **$\le -0.150$ nats/card** on both the missed-land-drop and open-mana slices (95% CI strictly $< 0$).
   **KILL** if `A3 − Shuffled-History` stays weaker than `-0.040` nats/card overall — indicates the opportunity filter is not extracting substantially more behavioral signal than static survivorship.
3. **Paradigm Dominance Over Single-Step Snapshot (Kill Gate):**
   **PASS** if A3 beats A0-Snapshot by **$\le -0.050$ nats/card overall** and beats it with 95% CI strictly $< 0$ on Turns 1–3, missed-land-drop, and open-mana slices.
   **KILL** if A3 fails to beat A0-Snapshot by at least `-0.030` nats/card — keep the simpler static model instead of adding a Rust window stream.
4. **Distillation Value Gate (Self-Simplification Gate):**
   **KEEP** counterfactual distillation only if A3 beats A2 by **$\ge 0.030$ nats/card** in the 500-game low-data regime **or** **$\ge 0.020$ nats/card** on open-mana / Turns 1–3 at 4,000 games. Otherwise **drop distillation** and ship NLL-only A2.
5. **Runtime & Parity Gate:**
   Incremental `advance` + 32-deck Mixture-Fisher sampling p95 **$< 3.0$ ms on CPU**, 100% materialization rate, Torch ↔ MLX max $|\Delta \log p| < 10^{-4}$, and ST-PIR (A3+) improves cross-policy NLL with median ESS $\ge 50\%$ of $W$.
6. **Stage-2 Gameplay Gate (before touching `ActorCritic`):**
   400 paired-deal **open-decklist** games (`w64` with 16-world shallow search: A3/A3+ vs Physical vs A0-Snapshot). Require **$\ge +15$ Elo ($\ge 52.2\%$ win rate, $p < 0.05$)** over Physical Deal before integrating `OpponentBeliefTokens` into `ActorCritic` self-play.

---

## 5. Honest Risks, Blind Spots, and Costs

1. **Edge Cases in Public Counterfactual Playability $\kappa(w_k, c)$.**
   Magic has cost reductions, alternate costs (foretell, flashback, convoke, delve), X-spells, modal DFCs, summoning-sick mana dorks, and narrow target restrictions ("nonblack", "power $\le 3$"). Writing a 100%-complete public castability checker without materializing the hand is brittle.
   - *Mitigation:* Keep $\kappa(w_k, c)$ strictly as a **soft neural feature**, never a hard support mask; cover the ~90% common cases (exact color-mana solver, land drop, instant/sorcery timing, coarse target bitmask) cleanly in Rust, and rely on `alpha_res` + exact `managym` legality inside ST-PIR for exotic mechanics.

2. **Biases in Counterfactual Policy-Likelihood Distillation ($r^\star_{k, c}$).**
   - *Single-card swap blind spot:* Evaluating $H^{(+c)}$ vs $H^{(-c)}$ misses multi-card combos (a card only castable/desirable alongside another hidden card).
   - *Opponent-policy overfitting:* Distilling `w64`'s policy bakes `w64`'s habits into the amortized filter; against a human who slow-rolls removal or bluffs differently, distilled hazards can be overconfident.
   - *Mitigation:* Joint NLL training calibrates the full joint law; Gate 4 explicitly drops distillation if NLL-only A2 already captures the signal; ST-PIR with defensive $\epsilon$-smoothing allows swapping $\pi_{\text{opp}}$ at inference time without retraining.

3. **First-Order Draw-Dilution Approximation.**
   Moment-matching $S^+ = \operatorname{logaddexp}(\log\frac{h}{h+d} + S^-, \log\frac{d}{h+d})$ tracks expected survival odds per card definition, not exact multi-card birth-cohort occupancy (e.g., knowing *at most one* of the opponent's 5 cards was drawn after a missed land drop implies $P(\text{lands} \ge 2) \approx 0$, whereas moment-matching slightly smears the new draw across slots).
   - *Mitigation:* The $M = 8$ mixture modes and group potential $\psi^{(m)}(\ell, i)$ absorb the dominant count-level cohort effects (such as capping $\ell \le 1$ right after a missed land drop) without paying the $O(T \cdot C)$ state explosion of exact birth-cohort tracking.

4. **3-Group Partition Blind Spots.**
   `LAND / INSTANT_SPEED / PROACTIVE` captures total lands and instant-speed interaction, but within-group cross-card correlations (e.g., Plains vs. Island color balance in a 2-land keep, or a 2-card sorcery combo) rely entirely on the $M = 8$ mixture components. If TLA limited hands exhibit strong color-pair structure beyond what 8 modes capture, we may need $M = 16$ or a lightweight color-balance feature inside the mode update.

5. **Engineering, Determinism, and Continuation Costs.**
   - Adding `PublicWindow` to `managym` touches core turn/priority flow and requires strict viewer-safety fuzzing (proving identical window streams across arbitrary permutations of opponent hidden hands — zero Arena-pause leakage!).
   - Counterfactual extraction during self-play co-training adds ~0.1–0.3 s/update of batched EMA policy evaluation and requires deterministic seeding for continuation reproducibility.
   - ST-PIR costs 1–3 retained `rollback_snapshot`s for the current turn plus one batched policy forward (~2–8 ms for $W = 16\text{–}32$); it is viable for search and Academy analysis, **not** for 1-ms policy-only rollouts or RL collection (which must stay on the amortized filter alone).

6. **Self-Play Non-Stationarity When Coupling Beliefs into `ActorCritic`.**
   Feeding a co-trained belief model into `ActorCritic` creates a feedback loop where belief drift shifts policy observations. Strict staging is mandatory: validate likelihood + open-decklist search Elo first (Gates 1–6), freeze or slow-EMA the belief filter during initial policy conditioning, detach all belief gradients from RL, and apply `belief_dropout = 0.2`.

7. **Search Is Still Not Equilibrium Solving.**
   Even with CPBF, ST-PIR, and belief-conditioned leaf critics $V_\phi(s, b_s)$, determinized PUCT / flat-MC cannot compute game-theoretic optimal mixed bluffing strategies (CFR / ReBeL). CPBF eliminates the worst pathologies of blind snapshot predictors and cheating determinized leaf critics at a tiny fraction of ReBeL's compute, while establishing the exact public-belief state representation required if Manabot ever upgrades search to public-belief value iteration.
