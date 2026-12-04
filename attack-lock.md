# Why self-play locks into always attacking

State as of 2026-11-19. Checkout `/Users/jack/src/manabot.graphy`, branch
`jack-heart/graphy`. Two follow-up runs are still training (see "In flight").

## Answer so far

The damped policy update balances two forces on the attack decision:

- a push toward declaring, because attacking is on average better against the
  current self-play opponent;
- a pull toward the uniform reference policy, weighted by τ.

The policy settles where they balance: **attack gap ≈ (mean retained advantage
of declaring) ÷ τ**. The default τ (`tau_scale` 0.05 ÷ position^0.3) is small
and decays, so the balance point drifts past a gap of about 9. There, declines
are no longer sampled and the policy cannot learn to hold back. That is the
lock.

"Attack gap" = declare logit − decline logit on a two-offer DECLARE_ATTACKER
decision, averaged over decisions in self-play games. It is the log-odds of
attacking: 0 = 50%, 2.4 = 92%, 4 = 98%, 6.6 = 99.9%, 9+ = 99.99%.

What is established, what is not:

| Claim | Status |
|---|---|
| The KL weight sets the attack rate (gap ∝ 1/τ) | Measured, one seed per weight |
| A simpler observation removes the average attack bias | No: the bare arm's mean gap climbs like the control's |
| A simpler observation makes combat depend on the board | Yes, one seed: the bare arm reads its own creatures' stats and the attacker's size when blocking by update 50–100; the control does not by 140 |
| The push toward attacking is real | Measured: scripted always-attack beats coin-flip attacking 63–65% |
| The engine changed between October and November | Ruled out: same scripted result on four engine revisions |
| Rescaling the timestamp column helps | Modestly on its own (+0.65 vs −0.04 on my 9/9); needed alongside removing per-name vectors |
| Why the October run escaped and November runs did not | Explained: Oct 30 added unscaled permanent timestamp (`L2 ≈ 8.3`) and Nov 5 added unit-variance `NameCandidateEncoder` vectors onto definitions (`L2 ≈ 6.3` vs `1.6` stats); removing both (`attack_lock_names`) restores board-dependent combat (+2.73 my 9/9, −0.63 opp 9/9, −2.56 block) by update 140 |
| A policy held off the lock goes on to learn when to attack | Tested (`attack_lock_long`, u250): holding KL ×4 alone learns stats very slowly (+0.42 / +0.58) while the name vector still drowns permanent tokens |

## Evidence

### KL sweep (`experiments/attack_lock_kl.py`, seed 41902, 60 updates, 256 streams)

| KL weight | Attack gap | Attacks declared, last checkpoint | Block gap |
|---|---|---|---|
| ×1 (control below) | 5.6–7.3 | 127 of 128 | 4.3–5.7 |
| ×2 (`attack-lock-tau2x`, update 140) | 2.4 | 120 of 133 | 1.05 |
| ×4 | 1.3–1.5 | 125 of 165 | 0.7–1.0 |
| ×16 | 0.37–0.44 | 109 of 176 | 0.24 |
| ×100 (ran out of time at update 50) | 0.07 | 116 of 230 | 0.05 |
| ×1000 | 0.00 | 92 of 210 | 0.01 |

Gap × weight is about 5–7 in every row. ×1000 pins the policy at uniform. In
every arm the gap barely varies between boards (spread 0.05–0.3 at ×4 and
above): nothing has learned *when* to attack by update 60.

### Observation arms (`experiments/attack_lock.py`, seed 41901, 140 updates)

Attack gap at updates 50 / 100 / 140:

| Arm | Gap | Attacks declared at 140 | Blocks declared at 140 | Gap shift when my creatures are 9/9 |
|---|---|---|---|---|
| Control | 5.62 / 7.34 / 6.59 | 127 of 128 | 20 of 24 | −0.16 |
| Timestamp ÷ 128 | 4.08 / 4.21 / 3.10 | 151 of 157 | 16 of 37 | +0.65 |
| Bare (no definition embeddings, facts, effects, shared context) | 3.86 / 4.73 / 5.80 | 152 of 153 | 10 of 24 | +1.15 / +2.09 / +1.86 |
| KL ×2 | 2.58 / 2.73 / 2.38 | 120 of 133 | 13 of 25 | +0.25 |

The bare arm is the only one that became board-dependent. At update 140 its
attack gap moves −1.80 when its creatures are made 0/1 and +1.86 when 9/9, and
its block gap moves −2.81 when the attackers are 9/9 and +2.22 when they are
0/1 and tapped (control: −0.62 for 9/9 attackers). An earlier version of this
report said the bare arm was not measured and behaved like the control; that
was wrong, the rows are in `scratch/attack-lock-probe/final.out`.

No arm's attack decision responds much to the opponent's blockers yet (bare:
−0.30 at update 140). The October run only did after about update 300.

The bare arm removes, among other things, the per-name embedding that
`NameCandidateEncoder.public_definitions`
(`manabot/backends/torch/_name_candidates.py`) adds unscaled onto every
definition embedding. That table is a default `nn.Embedding` (unit-variance
init) and was not in the October model. It is the leading untested candidate
for what else drowns the stats.

Two confounds in these runs: `elemental_self_play()` does not set
`value_aggregation`, so they used the `historical_mean` default; and facts
encode duration as two flags for values 1 and 2 only
(`manabot/policy/prepare.py`), so durations 3 and 4 read as absent.

### History: a gradual slide, no single breaking change

Same ten Elemental decks throughout.

| Run | Attack gap by update |
|---|---|
| MTG-183, Oct 25 | 4.4 → 5.5, then back to 1.3 by update 1000 |
| `c296951dc634`, Nov 8, depth 2 | 3.2 / 5.2 / 6.7 / 4.6 at updates 20 / 40 / 75 / 111 |
| `9dc7467fe36f`, Nov 8, update 300 | 6.3; blocks state-dependent (12 of 21) |
| `f9b2f54106e3`, Nov 8, depth 4 | 3.65 / 4.36 / 3.14 / 2.15 |
| `ab6897b250fc`, Nov 14, input v10 | 3.0 / 6.5 / 8.2 / 10.5 |

Locked checkpoints: `4218e16c4678` (decision-shapes-baseline, v10, 900 TLA
draft decks, update 500), `59718fe34945` (tla_frontier w64), `ab6897b250fc`
and `96f142a125e2` (Elemental, Nov 14, v10 and v11).

`experiments/reports/combat-attack-block-rates.md` (untracked, written by
another agent) says `4218e16c4678` trained on the ten Elemental decks. That is
wrong; it trained on the TLA draft decks.

### Other measurements

- **Advantage sign:** retained attack rows have positive mean advantage
  (`4218e16c4678` update 500: +0.048; MTG-183 update 50: +0.033); pass and
  block rows are negative.
- **Scripted players:** always-attack wins 63–65% against a coin-flip attacker
  on the October, Nov 8, Nov 14 and HEAD engines; never-attack wins 27–33%.
- **Token sensitivity at initialization:** setting my creatures to 9/9 changes
  the attacker's token by 32% in the MTG-183 model, about 5% in November v10
  and v11 models, and 9% with the timestamp rescaled.
- **Where the timestamp enters:** the native encoder writes each permanent as
  one numeric row (power/toughness about 0.1–0.6, timestamp a raw rank up to
  about 26, column `PERMANENT_TIMESTAMP_INDEX` = 35). `perm_embedding`
  (`manabot/backends/torch/policy.py:1039`, a linear → ReLU → linear
  projection) turns the row into the token and the definition embedding is
  added. CLAUDE.md says the model normalizes the timestamp as rank / 128; the
  code does not. The column was added Oct 30 in `f122d515bd`.
- **Ryan's report** (own trainer on managym): the same lock; raising the KL
  weight did not fix it. Their reading: near always-attack, the opponent rarely
  has blockers, so attacking keeps looking correct.

## In flight

`experiments/attack_lock_long.py`, experiment `attack_lock_long`, revision
`20c22cb08d00`, seed 41901, 400 updates at KL ×4 (`tau_scale` 0.2), launched
with a USD 5 cap on rented `mtg344-3090` machines:

- `attack-lock-long-tau4x` — default input (update 123 when this was written)
- `attack-lock-long-tau4x-timestamp` — timestamp ÷ 128 (update 111)

Question: once the lock is prevented, does the gap start to depend on the
board, and does the timestamp rescale speed that up? Read the block gap spread
and the "my creatures 9/9" / "opponent creatures 9/9" shifts at each milestone
(every 50 updates).

When they finish, confirm `etude machines` shows no `mtg344-3090` left rented.
`lium-4090-e29369481ff0` is listed as "starting" with a window that ended
2026-11-18 and about USD 5 against it; it is not from this study and was left
alone.

Spend so far: about USD 2.8 across `attack_lock` and `attack_lock_kl`, plus
about USD 3 expected for the long runs. The approved budget for the study is
USD 5–10.

## How to measure a checkpoint

Etude needs both Doppler projects:

    doppler run -p etude -c prd -- doppler run -p manabot -c prd --preserve-env=RUNPOD_API_KEY -- uv run --extra artifacts etude runs

Fetch raw policies (not EMA: at 0.999 the EMA is still near initialization
early in a run) and measure, from this checkout:

    doppler run --project manabot --config prd -- uv run --extra artifacts python scratch/attack-lock-probe/fetch_raw.py attack_lock_long attack-lock-long-tau4x@41901
    uv run python scratch/attack-lock-probe/sens2.py <checkpoint.safetensors> scratch/attack-lock-probe/ab6897b250fc.run.json 8

`fetch_raw.py` writes `<job>-raw-u<N>.safetensors` into
`scratch/attack-lock-probe/ckpt/`. `sens2.py`
plays 8 sampled self-play games and prints the gap, declared counts and the
gap shift under four board edits (my or the opponent's creatures made weak or
9/9). Checkpoints from these experiments load only with the working-tree
`input_ablation` code. `scratch/attack-lock-probe/final.out` holds the raw
output behind the KL-sweep and bare-arm tables. Older checkpoints need
`sens_old.py` or `sens3.py` run from a checkout of their era.

## Code state

Uncommitted on the branch; the same content is committed off-branch under
`refs/experiments/attack-lock` (`6d1e183126`, `8cff3bc4e0`, `20c22cb08d`) so
Etude can run it. Nothing is pushed.

- `manabot/infra/config.py`: `ModelConfig.input_ablation` (`none`,
  `timestamp`, `bare`).
- `manabot/backends/torch/policy.py`: applies the ablation in
  `_gather_object_embeddings`.
- `manabot/recipes/elemental.py`: `ElementalConfig` gains `input_ablation`,
  `tau_scale`, `checkpoint_every`, `recover_capacity`.
- `experiments/attack_lock.py`, `attack_lock_kl.py`, `attack_lock_long.py`.

The ablation switch is throwaway. The timestamp normalization is a real
mismatch with the documented contract and deserves its own change, with the
pinned-pilot compatibility that implies.

## Open questions

1. Why did MTG-183 come back down from 5.5 while Nov 14 runs passed 10 by
   update 111? Candidates not yet separated: the timestamp column (Oct 30),
   input v10/v11 changes, and recipe changes between the two dates.
2. Is a τ floor, or a larger early τ, the right default? ×2 to ×4 keeps
   declines sampled (8–24% of offers) at these run lengths.
3. Does the push toward attacking shrink once the opponent blocks well, or
   does self-play need something else (for example a league of past
   checkpoints) to see blockers often enough?

## Related work filed

Task `0c7efa`, "Encode every observation with the native encoder and delete
the Python one", is running. It is a simplification, unrelated to the lock:
training already uses only the native encoder.

## Later results (2026-11-19, evening)

### The per-name embedding is the main thing hiding creature stats

`experiments/attack_lock_names.py` (revision `611bf8e283`, seed 41901, 140
updates, default KL, USD 0.51): timestamp ÷ 128 and no per-name vector on card,
permanent and stack tokens (`input_ablation="names"`). Everything else is the
control's input. Gap shifts at update 140, raw output in
`scratch/attack-lock-probe/names.out`:

| Arm | Attack gap | Attack: my creatures 0/1 | Attack: my creatures 9/9 | Attack: opponent's 9/9 | Block: attackers 9/9 | Blocks declared |
|---|---|---|---|---|---|---|
| Control | 6.59 | +0.09 | −0.04 | +0.23 | −0.62 | 20 of 24 |
| Timestamp ÷ 128 | 3.10 | −0.15 | +0.65 | −0.11 | −0.73 | 16 of 37 |
| Timestamp ÷ 128, no name vector | 3.88 | −0.68 | +2.73 | −0.63 | −2.56 | 15 of 25 |
| Bare | 5.80 | −1.80 | +1.86 | −0.30 | −2.81 | 10 of 24 |

Dropping the name vector alone recovers the bare arm's board dependence, and
it is the first arm whose attack decision reacts to the opponent's creatures.
Its "my creatures 9/9" shift grew 0.78 → 1.89 → 2.73 at updates 50 / 100 / 140.
One seed.

### Holding the policy off the lock is not enough on its own

`attack_lock_long` stopped at its time limit near update 250 (USD 1.52 each).
At KL ×4 the attack gap stays at 1.2–1.6. Board dependence grows slowly:
"my creatures 9/9" shift 0.16 → 0.42 (default input) and 0.27 → 0.58
(timestamp ÷ 128) from update 100 to 250; block shift for 9/9 attackers about
−0.5 in both. Raw output in `scratch/attack-lock-probe/long.out`.

### Reading

Two separate problems. The average pull toward attacking is real and its level
is set by τ. Whether the policy learns *when* to attack is set by the input:
with the unit-variance name vector summed onto every object token, stats are
slow to matter; without it they matter within 50–100 updates. A run locks when
the first outpaces the second.

No arm has yet been run with both the name fix and a larger τ or a floor.

Total spend for the study: about USD 6.4. No `mtg344-3090` machine is left
rented.

## Root-cause synthesis & math (2026-11-20)

Full interactive derivation and column audit: `scratch/attack-gap-math.html`.

### 1. Why `gap ≈ advantage / τ` only holds below Δ ≈ 2.4 (the Reverse-KL cliff)

In `damped_policy_loss` (`manabot/backends/torch/rl.py:398–446`), steady-state
gradients with respect to the two-offer logit gap $\Delta = z_1 - z_0$ are:

- **Reverse-KL magnet pull:** $+\tau\,\pi_1 \pi_0\,\Delta$ (where $q = (\frac{1}{2}, \frac{1}{2})$).
- **Sampled $a=1$ advantage push:** $-\pi_0\,\bar{A}_1$.

Although $\pi_0 = 1/(1 + e^\Delta)$ cancels algebraically in $\Delta^* = \bar{A}_1 / (\tau\,\pi_1)$,
four nonlinear effects break the linear spring past $\Delta \approx 2.4$:

1. **Kinetic freeze & `float32` zeroing:** Every gradient leaving a `DECLARE_ATTACKER`
   row is multiplied by $\pi_0 \approx e^{-\Delta}$. The KL pull peaks at
   $\Delta \approx 1.54$ ($82\%$ attack, $0.224\tau$; corrected 2026-11-20, earlier text said 2.40, where the pull is $0.183\tau$ and already falling) and then decays exponentially
   to zero. Past $\Delta \approx 16.64$, `policy_logs` (`float32`) rounds $\ln \pi_1$
   to literal `0.0f32`, freezing `DECLARE_ATTACKER` while shared `policy_head`
   weights keep growing from other action types (explaining `+45.9` vs `+5.8` on
   `4218e16c4678`). By contrast, forward KL $\tau\,\mathrm{KL}(q \,\|\, \pi)$ has
   gradient $\tau(\pi_1 - \frac{1}{2}) \to +\frac{\tau}{2}$, which never vanishes.
2. **Loss of unattenuated minority updates:** Sampling $a=0$ gives an $O(1)$ score
   gradient $+\pi_1 A(0) \approx +A(0)$, whereas sampling $a=1$ gives $-\pi_0 A(1) \propto e^{-\Delta}$.
   Once $\Delta > 8$ ($\pi_0 < 3\times 10^{-4}$), a ~1,500-offer batch samples
   `a = 0` zero times.
3. **Persistent $\bar{A}_1 > 0$ at $\pi_1 = 1$ is critic error + filtering:** True
   action advantage $A(1) = (1 - \pi_1)\Delta Q \to 0$ as $\pi_1 \to 1$. Retained
   attack rows stay positive (`+0.048`) because `DECLARE_ATTACKER` occurs only
   when controlling untapped creatures while the critic under-predicts creature
   boards, and the 0.75 $|A|$ quantile filter drops quiet rows along with their
   $\tau\,\mathrm{KL}$ pull.
4. **Why `DECLARE_ATTACKER` locks harder than `DECLARE_BLOCKER`:** Both
   `DECLARE_ATTACKER` offers share `action_focus = [idx(attacker), -1]` and differ
   only in `declared` (col 17), meeting `z_attacker` purely additively in ReLUs
   (`policy_film` conditions only on whole-board mean). `DECLARE_BLOCKER` differs
   by the attacker's object token in focus slot 1 (`[idx(blocker), idx(attacker)]`
   vs `[idx(blocker), -1]`).

### 2. Why Oct 25 escaped, Nov 8 bent down, Nov 14 locked, and TLA got worse

Measured step-0 L2 norms (`hidden_dim = 64`) on an attacker's pre-attention token:

- `perm_embedding` (unscaled timestamp): `8.29 ± 3.64` (max `15.5`; ~99% timestamp energy)
- `perm_embedding` (`timestamp ÷ 128`): `1.61 ± 0.17` (P/T share ≈ `0.28`)
- `SemanticCardEncoder` compositional rules GRU: `2.42 ± 0.15`
- `NameCandidateEncoder` $\mathcal{N}(0,1)$ per-name vector (`8e5d152ab3`, Nov 5): `6.33 ± 2.98` (`0.0` on tokens)

Timeline match:
- **Oct 25 (`MTG-183`, v1):** Neither unscaled timestamp nor `NameCandidateEncoder`; init P/T token sensitivity **32%**, escaped `5.5 → 1.3`.
- **Nov 8 (`MTG-252`, v6):** Unscaled timestamp (`f122d515bd`, Oct 30), still no `NameCandidateEncoder`; peaked `4.4–6.7` and turned down (`6.7 → 4.6`, `4.36 → 2.15`).
- **Nov 9–14 (`tla_frontier` v9, `MTG-344` v10/v11):** Both present; init P/T sensitivity **5%** (**9%** with timestamp fix alone, **20%+** once name vectors leave definitions).
- **Why TLA amplified it:** (a) `sampled_self_play`'s `IterationSchedule` compressed $\tau$ onto `10,000` reference steps (`τ = 0.0102` at u50 on `tla_frontier`, `0.0063` on `decision_shapes` vs `0.0155` on Elemental); (b) 262–326 cards across 18k–810k draft pairs made washing out `L2 = 6.3` per-card noise 4–10× slower; (c) wider token/effect boards inflated raw timestamp ranks (`ReLU` + post-`LayerNorm` divides stats by $\propto 1/r$); (d) Firebending and Ally triggers reward early attacks.

### 3. Why an external `managym`-only trainer (Ryan's report) sees the same lock

Zero `manabot` code is required:
1. `managym.VectorEnv.encode_observations_into` lives in `managym` and writes raw `permanent::TIMESTAMP` (`1..60`) beside `0.2` P/T.
2. On a two-offer choice, standard PPO's Shannon entropy bonus $+\beta H(\pi)$ equals $\beta\ln 2 - \beta\,\mathrm{KL}(\pi \,\|\, \text{uniform})$ and has the identical vanishing gradient $\beta\,\pi_1\pi_0\,\Delta$.
3. `managym`'s shared-focus binary `DECLARE_ATTACKER` offers, default $\mathcal{N}(0,1)$ `nn.Embedding` card tables, and Magic's tapping asymmetry (an always-attacking clone leaves zero untapped blockers on the next turn) all arise without `manabot`.

### 4. Tasks delivering the fixes

- **`MTG-406` (PR #566):** Single native observation encoder; Python encoder deleted.
- **`MTG-404` (PR #567):** Native `ValueKind` + `scale`, per-column `input_readings` saved in checkpoints, `rank ÷ 128`, `signed_log` on unscaled counts/selectors, 4-flag fact durations, `value_aggregation="masked_mean"` restored in `elemental_self_play()`, and `ModelConfig.definition_names=False` for fresh models (names score `NameCard` candidates only).
- **`MTG-407` (PR #568):** `steps:8` threshold flags on stats, `one_hot` categories/selectors, `has_x`/`x` action columns, `ModelConfig.stream_norm` (per-stream `LayerNorm` + 3-stream knowledge + pre-norm attention), and `ModelConfig.focus_film` (bias-free multiplicative focus conditioning).
- **`MTG-408` (`2f43ad`, backlog):** Non-vanishing KL / $\tau$ floor in `DampedPolicyLearning`.
