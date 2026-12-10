# How a manabot learns

A manabot starts knowing only the legal actions at each decision. It plays
Magic against copies of itself, and the only feedback is who won. This guide
follows one training iteration from the first decision to the weight update,
and explains how a win at the end of a game becomes a change to the network.

It describes `DampedPolicyLearning`, the rule every current recipe selects
(the `TrainSelfPlay` field itself still defaults to the PPO `Learning` control),
with worked numbers, the code behind each stage, the questions a batch boundary
raises, and the exact [departures from the source recipe](#fidelity-to-the-sources).
The [README](../README.md#how-a-manabot-learns) has the loop in four sentences;
for running training, see [training.md](training.md).

![One training iteration: play, assign credit, filter and update, then repeat with new weights. Weights also feed an EMA, checkpoints and evaluation, which never feed back into the loss.](images/learning-loop.svg)

- [Words used here](#words-used-here)
- [1. Play](#1-play)
- [Can a batch contain unfinished games?](#can-a-batch-contain-unfinished-games)
- [2. Assign credit](#2-assign-credit)
- [3. Filter](#3-filter)
- [4. Update](#4-update)
- [Weights, checkpoints and evaluation](#weights-checkpoints-and-evaluation)
- [Reading a run](#reading-a-run)
- [Common questions](#common-questions)
- [Open questions](#open-questions)
- [What the evidence says](#what-the-evidence-says)
- [Influences](#influences)
- [Fidelity to the sources](#fidelity-to-the-sources)
- [Where the code lives](#where-the-code-lives)

## Words used here

| Word | Meaning |
| --- | --- |
| **Decision** | One point where a seat chooses among two or more legal actions. Forced decisions are played by the engine and never appear. |
| **Row** or **transition** | One recorded decision by a learning seat: observation, action, behavior log-probabilities, value, reward and end flag. |
| **Stream** | One native game slot. It plays games one after another. |
| **Trajectory** | The rows of one seat in order. Credit never crosses from one trajectory to another. |
| **Batch** | All rows collected for one iteration. |
| **Iteration** or **update** | One collect-and-learn cycle. It contains many optimizer steps. |
| **Behavior policy** | The frozen weights that played the batch. |

## 1. Play

`collect` steps every stream of a `Collector` in lockstep, so one forward pass
chooses actions for all of them. The network sees only the acting seat's
[viewer-safe observation](observation-and-model.md). Hidden cards and game
outcomes never enter it.

Each decision stores what the update will need later: the observation, the
chosen action, the behavior log-probabilities of every legal action, and the
behavior value estimate. The weights do not change during collection.

By default both seats learn. Each seat of each stream keeps its own trajectory,
so one game yields two trajectories with opposite rewards. With
`learning_seats="one"`, the other seat is played but its decisions are not
trained on. Random and frozen opponents are never trained on.

A row's reward is not known when it is recorded. It stays pending until that
same seat decides again (reward 0) or the game ends (the final result). The
next row in a trajectory is therefore this seat's next decision, however many
opponent decisions came between them.

![An interleaved game of decisions by seats A and B, with one forced decision, splits into one row sequence per seat. Seat A's last row has reward +1 and seat B's has -1; all other rows have reward 0.](images/game-to-trajectories.svg)

From `collect` in
[`manabot/training/rollout/collection.py`](../manabot/training/rollout/collection.py):

```python
slot = (
    2 * int(row) + int(acting[row])
    if collector.learning_seats == "both"
    else int(row)
)
collector._pending[slot] = _Pending(...)
```

Each stream and seat has its own slot, and a row stays pending in it until that
seat decides again or the game ends.

### Value

The expected game outcome from the acting seat's observation, under the
policies currently playing: $V(o) \approx \mathbb{E}[\text{outcome} \mid o]$.
From `ActorCritic.forward` in
[`manabot/backends/torch/policy.py`](../manabot/backends/torch/policy.py):

```python
logits, raw_value = self.forward_distribution(obs)
if self.config.value_kind == "categorical_wdl":
    probabilities = raw_value.softmax(dim=-1)
    value = probabilities[:, 2] - probabilities[:, 0]
else:
    value = raw_value.squeeze(-1)
```

`categorical_wdl` predicts loss, draw and win probabilities, and its value is
P(win) − P(loss), so a draw counts as 0; `scalar`, used by the baseline recipe,
predicts the outcome directly. The critic sees the same viewer-safe observation
as the policy, never the opponent's hidden cards, and its values are recorded
during collection and stay constant through the update.

## Can a batch contain unfinished games?

It depends on how the batch is closed, and there are two ways.

![Complete-game batches let each stream finish its game and idle until every stream is done. Exact-quota batches stop every stream at the same decision count, pausing unfinished games and bootstrapping them from a value estimate.](images/batch-boundaries.svg)

`batch_closure` declares which, independently of who learns.

**Complete games: no.** This is the default for new runs. `transitions` is a
floor on a stream's retained decisions, the total across seats when both learn,
unless `games_per_stream` is set, which replaces the floor with a game count. A
stream that has passed the floor stops at the end of its current game and idles
(`idle_stream_steps`) until every stream finishes. Rows are packed into one
`[rows, 1]` column with an end flag after each trajectory, and row counts vary
by batch. The collector asserts that the last row is an end, and
`bootstrapped_tail_fraction` is 0.

**Exact quota: yes.** With `batch_closure="exact-quota"`, the batch always has
`streams × transitions` surviving learner decisions (counting both seats when
`learning_seats="both"`), and error-free updates have zero idle stream steps:
every stream collects exactly `transitions`. With both seats, a failed game's
discarded rows are made up by the whole pool, so only the final round of that
update is narrower than the pool. One stream can hold the end
of a game begun in the last batch, some whole games, and the start of a game
that hasn't finished:

- With **one learning seat** (used by the scale ladder v1 run), the batch has
  rectangular shape `[transitions, streams]` and an unfinished game pauses at
  the learning seat's next decision.
- With **both learning seats**, trajectories are packed into
  `[streams × transitions, 1]` with explicit trajectory spans (`trajectories`),
  each ending at either a real game result or a frozen critic bootstrap. When a
  stream hits its quota mid-game, each seat with a pending decision bootstraps
  from its current viewer-safe observation read under the collecting weights —
  the acting seat from its next decision observation, and the waiting seat from
  a viewer read of that position (evaluated by the same critic, which trains on
  own-decision observations, affecting at most one waiting-seat row per stream
  per update).

Exact quota rejects `games_per_stream`, `snapshot`, adaptive collection,
two-model `opponent_mode="learning"` (`collect_pair`), and `game_errors`
without `recover_capacity=True`. With both learning seats it also rejects
`model.recent_events=True`: viewer reads at a cut carry no event history. One
seat bootstraps from its paused decision observation, which keeps its events.

At an unfinished game's boundary, no action is sampled for the cut observation.
Three things follow:

1. **The value network stands in for the outcome.** Target computation evaluates
   `V(next_obs)` with the collecting weights, before any optimizer step, and
   uses it as the span's successor. No reward is invented, and the row is not
   treated as a game end.
2. **These rows never see the real result directly.** They learn about the
   outcome only through that value estimate. The rest of the game lands in the
   next batch, whose rows do receive the result.
3. **No sampled action crosses the update.** The next batch chooses the paused
   decision again with the new weights, so all rows in a batch share one
   behavior policy. A single game can still be played by several versions of
   the policy.

A stream can also hit a true game end in the middle of a batch. The end flag
cuts both the value lookup and the running sum at that row, so one game's
credit never reaches the game before it. When a one-seat stream's last row is
itself a game end, `next_obs` belongs to a fresh game and is ignored; in a
packed two-seat batch, terminal spans carry no bootstrap index.

An unfinished game always comes from a deliberate pause. A game that the engine
truncates raises an error instead of counting as a draw, and a run that hits
its deadline during collection raises without training on the partial batch.
With a game error policy, a failed or truncated game's rows are deleted from
the batch and its receipt keeps the replay inputs. See [game failures](training.md#game-failures).

## 2. Assign credit

Credit is computed once for the whole batch, before any weights change.

The **reward** is +1 for a win, −1 for a loss and 0 for a draw, on the last row
of a trajectory. Every other row has reward 0, and there is no shaping.

The **advantage** says how much better things went than this decision's value
estimate predicted. It uses generalized advantage estimation with no
discounting (γ = 1):

$$\delta_t = r_t + V_{t+1} - V_t \qquad A_t = \delta_t + \lambda A_{t+1}$$

At an end, $V_{t+1}$ and $A_{t+1}$ are zero. At a paused tail, $V_{t+1}$ is the
bootstrap and $A_{t+1}$ is zero. Advantages use λ = 0.5, which leans on the
value network and gives low-variance credit near the decision. With a
categorical value head, $V$ is P(win) − P(loss).

The **value target** is what the value output should have said. It is the same
recursion with λ = 0.8, which leans more on what actually happened. A
categorical value head uses a three-way loss/draw/win mixture with the same λ
and a one-hot terminal. A scalar head uses $A_t + V_t$.

Damped policy learning configures the policy and value traces independently with
`policy_lambda_clock` and `value_lambda_clock`. Both default to `"decision"`.
Any of five clocks can drive either trace (and the optional selection trace
below):

| Clock | What advances the trace counter `c` | Multiplier from `t` to `t+1` |
| --- | --- | --- |
| `"decision"` | Every decision of that seat (default) | $\lambda$ |
| `"own-turn"` | That seat starting a new turn — Main 1, combat, Main 2 and the following opponent turn share one round; an extra turn starts a new round | $\lambda^{\Delta c}$ |
| `"phase-segment"` | Four boundaries per normal round: own Beginning+Main 1, Combat (each additional combat adds one boundary), Main 2+Ending, and the opponent's turn; end-the-turn cleanup jumps to Ending without decreasing | $\lambda^{\Delta c}$ |
| `"game-turn"` | The game's turn number, stepping once on each player's turn | $\lambda^{\Delta c}$ |
| `"non-pass"` | Increments by 1 after each non-`PRIORITY_PASS_PRIORITY` decision and by 0 after a pass, so priority passes are transparent | $\lambda^{\Delta c}$ |

Terminals and bootstrap cuts still stop the trace on every clock. Requesting a
non-`"decision"` clock on a batch whose `clock_readings` is `None` raises
`ValueError` naming the clock, and a decreasing counter within a trajectory
raises `ValueError`.

The backend's `transition_gae` calls the shared
[`policy/returns.py`](../manabot/policy/returns.py) recursion. Its equivalent
row-by-row form is:

```python
for step in reversed(range(len(rewards))):
    live = (~ends[step].bool()).to(rewards.dtype)
    delta = rewards[step] + gamma * live * following - values[step]
    tail = delta + gamma * lam * live * tail
    advantages[step] = tail
    following = values[step]
return advantages, advantages + values
```

With the default decision clock, time advances on recorded decisions of the
same seat. `live` cuts both the bootstrap and the trace at a game end, so credit
never crosses into another game. `gamma` is always 1 here. Advantages are never
normalized: they stay in outcome units, which gives the filter's 0.01 floor a
fixed meaning.

### A worked example

A seat makes three decisions with values 0.1, 0.3 and 0.6, then wins.

| Decision | $V_t$ | $\delta_t$ | Advantage (λ=.5) | Value target (λ=.8) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.1 | 0.3 − 0.1 = 0.2 | 0.45 | 0.796 |
| 2 | 0.3 | 0.6 − 0.3 = 0.3 | 0.50 | 0.92 |
| 3 | 0.6 | 1 − 0.6 = 0.4 | 0.40 | 1.0 |

Now suppose an exact-quota batch closes after decision 2, with the game paused
at decision 3. The 0.6 is a bootstrap, and the win isn't known yet.

| Decision | $V_t$ | $\delta_t$ | Advantage (λ=.5) | Value target (λ=.8) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.1 | 0.2 | 0.35 | 0.54 |
| 2 | 0.3 | 0.3 | 0.30 | 0.60 |

Decision 2's advantage drops from 0.50 to 0.30 because it no longer sees
decision 3's surprise. A wrong value estimate at the pause passes straight into
these rows, which is the cost of an exact quota. The tables are real outputs of
`transition_gae`.

The bootstrap isn't a special case. Every row's $\delta_t$ already uses the next
value estimate, and the real result fades by λ per decision. Twenty decisions
from the end of a game, the result carries weight $0.5^{20} \approx 10^{-6}$ in
the advantage and $0.8^{20} \approx 0.01$ in the value target. In both batch
modes, most decisions learn about the outcome through the value network, so
advantage quality depends mainly on critic quality. A pause only cuts the last
few rows' trace short: about 2 rows' worth for advantages and 5 for value targets.

![Three curves show lambda to the power of decisions before game end. At lambda .5 the weight is near zero by ten decisions, at .8 by about thirty, and at .95 it is still about .13 at forty.](images/credit-fade.svg)

| Decisions before game end | λ = .5 | λ = .8 | λ = .95 |
| ---: | ---: | ---: | ---: |
| 1 | .5 | .8 | .95 |
| 5 | .03 | .33 | .77 |
| 10 | .001 | .11 | .60 |
| 20 | .000001 | .012 | .36 |

### Comparing clocks offline

Before spending GPU hours on a clock or filter change, measure how each clock
behaves on a fixed checkpoint with `scripts/credit_assignment_probe.py`. Both
subcommands write `summary.json` into `--out-dir` and print formatted Markdown
tables; `--population` chooses held-out trophy deals (`tla-fdn` by default, or
`tla`/`fdn`, using corpora fetched via `manabot.data`) or `elemental` for the
built-in ten-deck set. With `tla-fdn`, filter replay draws each seat's set
independently with equal TLA and FDN probability, then draws uniformly among
that set's playable held-out pools. Branch probe alternates sets between games.

The commands below use the TLA/FDN champion's raw update-400 policy. Set
`CHECKPOINT` to its local path. For another checkpoint, choose a population
compatible with the checkpoint's recorded deck binding.

```sh
# 1. Replay every clock and filter variant on one collected batch
uv run python scripts/credit_assignment_probe.py filter-replay \
  --checkpoint "$CHECKPOINT" \
  --population tla-fdn --backend torch --device cpu \
  --streams 4 --transitions 16 --out-dir /tmp/probe-demo/filter-replay
```

The 64-row CPU run on the parent produced these rows.

```text
| trace | adv_std | advantage_scale | kept_global | kept_decoupled | kept_action_type | kept_within_round |
| --- | --- | --- | --- | --- | --- | --- |
| decision-0.50 | 0.1103 | 1.0000 | 0.2500 | 0.2500 | 0.2969 | 0.2812 |
| own-turn-0.10 | 0.1215 | 1.0088 | 0.2500 | 0.2500 | 0.3125 | 0.2812 |
| phase-segment-0.70 | 0.1321 | 0.9168 | 0.2500 | 0.2500 | 0.3125 | 0.2812 |
```

`filter-replay` reports `advantage_std` over the whole batch. The empirical
`advantage_scale` divides the mean absolute `decision-0.50` advantage by the
trace's mean absolute advantage on the same rows retained by `decision-0.50`.
The scale is `null` in `summary.json` when no rows are retained or the trace's
advantages on those rows are all zero.

The probe also reports observed round size (each round weighted equally and
each row weighted equally), `bootstrapped_tail_fraction`, and retention sliced
by action type, terminal distance (`terminal`, `1-4`, `5+`, `censored`), position
within the round, and cast timing across four filter variants (global, decoupled
`decision-0.50` selection, action-type stratified, and stratified by position
within a round). Each filter keeps ties at the 75th percentile and applies
the training floor of 0.01. Rounds at a batch boundary can be partial.
The fork report compares the declared Phase 0d scales with those measured
in the 16,384-row replay under
[advantage scales](../experiments/reports/credit_assignment_forks.md#advantage-scales).

```sh
# 2. Measure paired cast-vs-pass Q and unbiased per-clock bias/variance/MSE
uv run python scripts/credit_assignment_probe.py branch-probe \
  --checkpoint "$CHECKPOINT" \
  --population tla-fdn --backend torch --device cpu \
  --roots 12 --rollouts 4 --out-dir /tmp/probe-demo/branch-probe
```

`branch-probe` samples priority positions offering both a spell cast and a pass
across `main1`, `main2`, and `opponent_turn`, pairs the pass slot against the
policy's modal cast slot across `--rollouts` continuations with paired
library-shuffle seeds, and reports paired `Q(cast) - Q(pass)` alongside finite-K
unbiased squared bias, variance, and MSE across `decision` (`0.50`/`0.85`),
`own-turn` (`0.00`/`0.10`/`0.30`/`0.50`), `phase-segment` (`0.50`/`0.70`),
`game-turn` (`0.50`/`0.70`), and `non-pass` (`0.50`). Truncated or
capacity-failed continuations remove the entire cast/pass pair. Each root
contributes equally to a phase summary. The paired standard error uses
differences across roots. The JSON includes results by phase and forced
action, along with the number of complete pairs and skipped roots. Roots
with fewer than two complete pairs do not contribute to variance or MSE.

## 3. Filter

Most decisions teach little: their outcome matched the estimate. The filter
keeps rows whose |advantage| is at or above both the batch's 0.75 quantile and
0.01. That keeps about a quarter of rows, and all ties survive.

Selection uses magnitude, so strongly bad decisions stay alongside strongly good
ones. By default, a dropped row leaves both the policy and value losses;
`filter_scope="actor"` keeps every row for the value loss, and
`snapshot_critic_scope="all"` keeps every positive-weight snapshot row for the
value loss while keeping fresh filtering under `filter_scope="actor_critic"`.
Advantages are not renormalized after filtering. If nothing survives, the
iteration still counts but takes no optimizer step. Mixed snapshot batches apply
the filter separately to eligible fresh and snapshot rows.
[Snapshot learning rules](training-loop.md#rloo-baselines-stratified-filtering-and-plr)

These are the last five decisions of a real lost game, from a batch that kept
81 of 324 rows on an untrained network. `uv run python scripts/inspect_batch.py`
prints this view in a few seconds:

| To end | Value | Advantage | Kept |
| ---: | ---: | ---: | --- |
| 4 | −.132 | −.054 | |
| 3 | −.155 | −.063 | |
| 2 | −.160 | −.118 | Yes |
| 1 | −.056 | −.443 | Yes |
| 0 | .003 | −1.003 | Yes |

From `selected_moves` in
[`manabot/training/updates/selection.py`](../manabot/training/updates/selection.py):

```python
magnitude = advantages.detach().abs()
threshold = max(float(torch.quantile(magnitude, quantile)), minimum)
return magnitude >= threshold
```

When most advantages fall below 0.01, the floor sets the cut and far fewer than
a quarter of rows survive.

### Decoupling selection and stratifying by action type

Changing the policy trace clock changes both the advantage values and which rows
cross the 0.75 quantile. To isolate the two effects, `DampedPolicyLearning` adds
three optional controls (all serialized explicitly in `model_dump()`):

```python
from manabot.training.learning import DampedPolicyLearning

learning = DampedPolicyLearning(
    gradient="damped_policy",
    policy_lambda_clock="own-turn",
    policy_lambda=0.10,
    selection_lambda_clock="decision",
    selection_lambda=0.50,
    advantage_scale=0.45,
    filter_stratify="action_type",
)
```

- **Decoupled selection trace** (`selection_lambda_clock` and
  `selection_lambda`, both `None` by default): when set, the filter ranks rows
  using that clock and λ while the policy update uses the policy trace's
  advantages. Set both fields together; supplying only
  one raises `ValidationError`. Leaving both `None` reuses the policy advantages
  with no extra GAE pass.
- **Action-type stratification** (`filter_stratify="action_type"`, default
  `"none"`): applies the quantile and 0.01 floor separately inside each
  `(source, action_type)` subgroup and merges kept indexes in batch order, so
  high-variance action types cannot crowd out rarer ones. Because each subgroup
  has its own cut, aggregate `selection_threshold` and `floor_binds` report
  `None` while per-source `retention_rate` stays reported.
- **Surrogate advantage scale** (`advantage_scale`, default `1.0`): positive
  finite scalar multiplying the clipped policy surrogate (see [Update](#4-update)).

## 4. Update

The update makes one pass over the batch, in batch order, with no shuffling.
Each minibatch is a window of the flattened rows as wide as the stream count.
Filtered rows are removed within the window, and an empty window is skipped.

Per retained row, with $r$ the ratio of current to behavior probability for the
chosen action:

$$L_\pi = -\min\big(rA,\ \mathrm{clip}(r, 0.8, 1.2)\,A\big) + 0.1\,\mathrm{KL}(\pi \,\|\, \pi_{\text{behavior}}) + \tau_i\,\mathrm{KL}(\pi \,\|\, \pi_{\text{magnet}}) + \varepsilon\,\mathrm{KL}(\pi_{\text{magnet}} \,\|\, \pi) + c\,\big(\mathrm{logsumexp}(z_{\text{legal}})\big)^2$$

The total loss is the mean of $L_\pi$ over retained rows plus the value loss:
cross-entropy for a categorical head, squared error for a scalar one. Each term
has a separate job:

- **The clipped ratio** pushes up actions with positive advantage and pushes
  down the rest, and stops pushing once the policy has moved 20%. Ratios matter
  even in one pass, because earlier minibatches have already changed the weights.
  Setting `advantage_scale` (default `1.0`, must be finite and strictly positive)
  scales this surrogate term without per-batch advantage normalization; filter
  thresholds, value targets and `value_scale/advantage_std` stay in unscaled
  outcome units, and each update logs `advantage_scale`.
- **KL to behavior** limits how far one iteration moves the whole distribution,
  including actions that weren't chosen.
- **KL to the magnet** pulls toward a fixed reference: uniform over action
  types, then uniform within a type. A spell with dozens of target choices then
  gets no more prior weight than a single attack. Its strength τ decays.
- **The forward-KL floor** pulls each legal offer toward its magnet weight q.
  In a two-offer balance with a fixed advantage gap δ, a rare offer has
  probability about ε·q/δ when the forward KL dominates the reverse KL.
  Set ε with `reference_forward_kl`. Its default is 0.
- **Policy-logit z-loss** adds $c\,\big(\mathrm{logsumexp}(z_{\text{legal}})\big)^2$
  per retained actor row (over legal policy logits $z_{\text{legal}}$) to keep
  the legal log-partition near zero. Set $c$ with `logit_z_loss`. On
  `DampedPolicyLearning` it defaults to `1e-4` (pass `logit_z_loss=0` to turn
  it off).
  [Influences](#influences) says where each term comes from.

The **behavior policy** is the frozen weights that played the batch, and the
ratio measures how far the learner has moved from them. From
`damped_policy_loss` in
[`manabot/training/updates/objective.py`](../manabot/training/updates/objective.py):

```python
chosen_behavior = rl.action_logs(behavior_logs.detach(), actions)
ratio_logs = rl.action_logs(logs, actions) - chosen_behavior
surrogate = rl.clipped_surrogate(ratio_logs, advantages, clip)
```

Collection stores log-probabilities for every legal action, because the KL term
needs the full distribution and not only the sampled action. This is a
per-action correction; there is no trajectory-level importance weighting.

The **magnet** is a fixed reference policy built for each row from its legal
actions. From `reference_distribution` in
[`manabot/policy/prepare.py`](../manabot/policy/prepare.py), in NumPy:

```python
slots = types + width * np.arange(valid.shape[0])[:, None]
counts = np.bincount(
    slots.ravel(), weights=valid.ravel(), minlength=valid.shape[0] * width
)
counts = counts.reshape(valid.shape[0], width).astype(np.float32)
weights = valid / np.take_along_axis(counts, types, -1).clip(min=1)
return (weights / weights.sum(-1, keepdims=True)).astype(np.float32)
```

Each action type present gets equal mass, split evenly among that type's legal
actions. The reverse KL and the optional forward KL both sum over legal actions.

### Why the floor is a forward KL

On a two-offer choice with probability π of one offer and logit gap g, the
reverse-KL gradient on its logit is τ·π(1−π)·g for a uniform magnet.
The restoring gradient peaks at about 0.224τ when |g| = 1.54 (the more
likely offer has probability 0.824). At large gaps its magnitude decays
as τ·|g|·exp(−|g|). In float32 the dominant
probability can round to one while the rare offer still has a small restoring
gradient. The forward KL's pull,
ε·(π − ½) on a two-offer choice and ε·(π_a − q_a) per legal offer in general,
is zero at the magnet and approaches magnitude ε/2 at a saturated two-offer
choice. In a many-offer decision, a rare offer receives a pull of about ε·q_a.
The magnet shares mass within each action type, so two rare offers can
receive different pulls.

Turn it on with one field of the learning record:

```python
from manabot.training.learning import DampedPolicyLearning

learning = DampedPolicyLearning(gradient="damped_policy", reference_forward_kl=0.002)
```

Each update records `reference_forward_kl_coefficient` (ε). The KL panel
shows `reference_forward_kl`, the mean KL(magnet ‖ π) in nats over actor
rows in the last optimized minibatch, including when the floor is off. The
weight stays constant as τ decays. A negative weight is refused. A stored
learning record or capture row without the key reads 0; new serialized
learning records always write `reference_forward_kl` explicitly (`0` when off).

At ε = 0.002 a two-offer choice with a constant advantage of 0.06 at τ = 0.0063
settles at a gap of about 3.6, where the rarer offer is still sampled about 2.6%
of the time; without the floor it settles near 9.5 (0.01%). These are balance
points for one decision with a fixed advantage, not predictions for a run.

### Bounding the policy logit scale (z-loss)

Adding the same constant to every legal logit leaves a row's action
probabilities unchanged. The PaLM z-loss (Chowdhery et al., 2022) penalizes
that drift by pulling the legal log-partition toward zero. It adds
$c\,(\operatorname{logsumexp}(z_{\text{legal}}))^2$ to each retained actor
row in the damped policy objective. This is an extension to Ataraxos and
applies only to the policy head (`categorical_wdl` value logits are excluded).

`DampedPolicyLearning` enables `logit_z_loss=1e-4` by default, alongside
`ModelConfig.attention_qk_norm=True`. In the exploratory
`l4_depth_stabilizers` screen (interim report at `12d3f9acb`), the pair held
the mean squared legal log-partition at 5.6–5.8 where controls grew to 58–71,
kept the deep layers of a 12-layer stack moving, and had no rejected steps;
its first 8-layer strength reading at u200 was +7.0 ± 8.6 points against
`native-v4`, an interval that crosses zero. Pass
`logit_z_loss=0` to disable it; the lower-level `damped_policy_loss` helper
keeps `logit_z_loss=0.0` so `DampedPolicyLearning` is the config authority:

```python
from manabot.training.learning import DampedPolicyLearning

default = DampedPolicyLearning(gradient="damped_policy")
default.model_dump()["logit_z_loss"]    # 0.0001

disabled = DampedPolicyLearning(gradient="damped_policy", logit_z_loss=0)
disabled.model_dump()["logit_z_loss"]   # 0.0
```

The coefficient must be finite and nonnegative. Every active field on
`DampedPolicyLearning`, `Learning`, and `Kickstart` is written explicitly in
`model_dump()` (including `0`, `1`, and `None` defaults), and self-play saves
and validates the learning record on resume ([recovery](training.md#recovery)).
Each update logs the coefficient as `logit_z_loss_coefficient`. The
`logit_z_loss` metric is the mean squared legal log-partition using the actor
weights from the last optimized minibatch, before applying the coefficient.
The `ML` report plots it on a log scale even when the coefficient is zero.

### Kickstarting with a decaying teacher loss

A fresh student of any architecture (`ModelConfig`) can train with an auxiliary
distillation loss from a frozen published teacher checkpoint whose weight decays
to exact zero (Schmitt et al., 2018):

```python
from pathlib import Path
from manabot.training.learning import DampedPolicyLearning, Kickstart

learning = DampedPolicyLearning(
    gradient="damped_policy",
    kickstart=Kickstart(policy_weight=0.2, fade_updates=200, schedule="linear"),
)
```

Set `teacher=Path(...)` on `SelfPlay` alongside `learning.kickstart`. The
teacher is admitted against the run's observation space and deck setup,
independently of the student's width, depth, heads or architecture, and remains
frozen in eval mode. A teacher trained with a 512-fact limit can read rows from a
2,048-fact run. [Checkpoint compatibility](observation-and-model.md#observation-limits-and-compatibility)

While kickstarting is active, the teacher supplies
`teacher_policy_weight * KL(π_teacher ‖ π_student)` on actor-selected rows.
A positive teacher value weight also adds the critic loss against the teacher's
value predictions, scaled by `teacher_value_weight`. The teacher runs under
`no_grad` on the rows that need either target. With actor-only filtering and
zero teacher value weight, the critic still trains on every positive-weight row.
Each execution chunk's first pass computes and checks its detached teacher
targets. Later epochs in the same update reuse them.

The kickstart schedule (`"linear"` or `"cosine"`)
decays monotonically over `fade_updates` (1-based updates) or `fade_transitions`
(completed learner decisions) to exact zero, after which teacher admission and
forward passes stop completely and the teacher is released. `tau`,
`reference_forward_kl` and behavior collection remain unchanged (pure on-policy
student self-play). Etude saves the teacher SHA-256 on `Counts` and refuses a
changed or missing teacher on resume.

![Constants from collection feed the policy, damping and value terms. Gradients reach only the live network, through one shared encoder.](images/gradient-flow.svg)

Rewards are not backpropagated. Advantages, value targets, behavior
probabilities and the magnet are constants by this point. Each row is an
independent forward pass on its stored observation, with no backpropagation
through game time. The game's result reaches the weights only as those numbers.

Both losses train one shared encoder. The gradient norm is clipped to 0.267
before each Adam step. The Scene probe also tested `separate_critic_clip=True`,
which gives the critic readout and the remaining parameters independent
`max_grad_norm` limits. The shared encoder and `value_token` belong to the
second group. When both groups reach the limit, the global post-clip norm is
`sqrt(2) * max_grad_norm`. The probe found no strength advantage and kept
global clipping for the screen. [Probe results](../experiments/reports/tla_scene_stabilized.md#probe-at-update-200)

Step sizes depend on the absolute iteration $i$:

$$\text{lr}_i = \mathrm{clip}(0.5\,/\,i^{1.1},\ 5\times10^{-6},\ 10^{-4}) \qquad \tau_i = 0.05\,/\,i^{0.3}$$

An `IterationSchedule` can rescale $i$ so a short run covers the same curve:
update $u$ of a run with horizon $S$ sits at $i = 1 + 9{,}999\,(u-1)/(S-1)$.
Without one, a run of a few hundred updates never leaves the learning-rate
clamp, which holds until $i \approx 2{,}305$. New sampled-roster recipes
(`manabot.recipes.builders.sampled_self_play`) take the measured seconds per
update and declare $S$ as the updates the wall reaches at that cost
(`fitted_horizon`), capped at 10,000; regimes that omit a schedule keep the
absolute iteration.

For a positive `warmup_updates` of $N$, update $k \le N$ multiplies its clamped
learning rate by $\frac{k-1}{N}$. Adam accumulates moments at zero learning
rate on update 1 and uses the full scheduled rate from update $N+1$.
Warmup follows the absolute update clock through resume. The default is zero.
[Starting from trained weights](training.md#reuse-a-published-policy)

An optional `WsdSchedule` (`DampedPolicyLearning.wsd_schedule`) replaces the
power-law learning rate with Warmup-Stable-Decay: constant `peak_lr` on the
plateau (indefinitely when `decay_start_update` and `decay_updates` are `None`),
then linear or cosine decay from `decay_start_update` over `decay_updates` to
`final_lr`, using $t = \min(1, (i - i_{\text{decay}} + 1) / D)$. The same
`warmup_updates` multiplier applies on updates $k \le N$, while $\tau$ keeps
its existing schedule ([schedules and clocks](training.md#schedules-and-clocks)).

The PPO-style `Learning` rule remains as a control. It normalizes advantages
and shuffles minibatches, and may take several epochs. Its learning rate and
damping decay with the fraction of a declared `horizon` completed
(`Learning(horizon=64)`), never with the update a run happens to stop at
([schedules and clocks](training.md#schedules-and-clocks)).

## Weights, checkpoints and evaluation

Training keeps two sets of weights. The **raw** weights are the learner, and
they play the next batch. The **EMA** is an average updated once per outer
iteration, including iterations the filter emptied. `DampedPolicyLearning`
defaults to `ema=0.99` (~69-update half-life, 100-update effective window)
with `ema_warmup=True`, ramping from `0.1` on update 1 (the window stays near
10% of training age) to `0.99` once 890 outer updates have completed ([schedules and clocks](training.md#schedules-and-clocks)).
Discovery batches with zero sample weight skip both Adam and EMA. A recipe can
collect with the EMA by setting `behavior="ema-self"`; otherwise it is only an
evaluation output.

A checkpoint is bound to the meaning of what it reads and chooses: its input
columns, token names and action kinds, each by name. It keeps loading as cards
are added and as the engine changes; `model_interface` in
[`manabot/model/interface.py`](../manabot/model/interface.py) decides, and a
refusal names the column, key or field that no longer means what the model
learned ([running a checkpoint on a later revision](observation-and-model.md#running-a-checkpoint-on-a-later-revision)).
Evaluation runs outside
the training clock and plays on held-out deals with both decks and seats
([evaluation.md](evaluation.md)). Its scores don't affect the loss. A run's
selection rule is `last-complete-raw`, never the best seed or best evaluation,
so a result can't be picked by looking at the test.

## Reading a run

| Question | Metric | Reading it |
| --- | --- | --- |
| Is the agent improving? | Evaluation scores | The only strength signal. Self-play results can't show it, because both seats are the same agent. |
| Did batches contain unfinished games? | `bootstrapped_tail_fraction` | Share of seat trajectories that end with a critic bootstrap. Each completed game or paused tail for a learning seat contributes one trajectory. |
| Is the filter working as designed? | `retained` / `rows` | Should sit near a quarter. |
| Is the policy moving too fast? | `collection_kl`, `numerical/clip_fraction` | Rising values mean updates are pushing against their limits. |
| Do collection and learner forwards agree? | `numerical/behavior_log_ratio_abs_max`, `numerical/behavior_log_ratio_selected_abs_max` | Should stay near zero on `current-self` and `random` runs; a jump signals precision, kernel, compile or train/eval-mode drift before the first optimizer step. |
| Is exploration collapsing? | `entropy` | A fast fall means the policy is committing early. |
| Are curriculum stages learning without forgetting? | `cohort/{old,new}/*`, `progress_probe/{old,new}/*` | Splits final-epoch losses/KL/entropy and optional CRN win rates between previously seen (`old`) and newly introduced (`new`) deck groups. |
| Where does credit concentrate? | `selection_groups/<action type>/<terminal distance>/rows` | Shows which decisions, and how far from game end, survive the filter. |

Loss values describe the last minibatch of an iteration, and policy loss is not
log loss. Full definitions are in [monitoring](training.md#monitoring) and
[experiment-metrics.md](experiment-metrics.md).

## Common questions

**Why doesn't λ = 1 use the actual result everywhere?** It would, at the price
of high variance: a game has many decisions, and one result says little about
any single one. Lower λ trusts the value network more. The two different λs
let advantages stay stable while value targets stay close to real outcomes.

**Does the opponent's play affect credit?** Only through what happens next. The
opponent's decisions add no rows and no discount steps to this seat's trajectory.

**Are both seats of one game trained together?** Yes, as separate trajectories
in the same batch with opposite rewards. Each seat's rows come from its own
viewer-safe observations.

**Is there a replay buffer?** No. Each batch is used for one pass and discarded,
and no trajectory-level importance correction is applied.

**Why does a complete-game batch wait for slow games?** A stream past its floor idles
until the last stream finishes, so the batch can be built from complete games.
That idle time is the price of having real outcomes on every trajectory.

## Open questions

- **How far back should a result reach?** In one baseline, Allies reached
  87–88% against a scripted opponent while Lessons climbed slowly from 5/150
  to 32/150 ([current baseline](../experiments/reports/current-baseline.md)). Credit
  reach might be part of the reason, but that's untested.
- **What does the advantage filter do?** Only about the top quarter of rows
  by |A| train, and both KL terms apply only to those rows. Filtering on a
  sampled advantage may change where the update converges. A game with exact
  exploitability could test that directly.
- **Which decisions actually lost the game?** Strong players can often point
  to one in a replay. Those judgments could become fixed test positions that
  track what a policy has learned.
- **Is the policy improving, or circling?** A payoff matrix across checkpoints
  from different points in training can separate the two
  ([durable progress](../manabot/RESEARCH.md#durable-progress)).

## What the evidence says

Most of this recipe is inherited from the paper and is being tested on Magic
one switch at a time. These are the results the guide leans on:

- **Terminal reward only.** Potential shaping matched it and pay-per-event
  shaping lost to it by about 14 points
  ([exp-04](../experiments/reports/exp-04-potential-shaping.md)), in an earlier world.
- **Technique screens.** Each Ataraxos component has its own status in the
  [technique screen](../experiments/reports/ataraxos-technique-screen.md) and
  [ablations](../experiments/reports/ataraxos-mtg-ablations.md). The recipe is not a
  demonstrated strength result as a whole.
- **Scale.** The largest run so far is MTG-183, one seed on ten decks for
  331M learner decisions ([protocol](../experiments/protocols/elemental-183.md));
  the one-seat [scale ladder](../experiments/reports/scale-ladder.md) is the largest
  exact-quota run. Both are summarized in the [README](../README.md#scale).

## Influences

None of these methods is new here. Each row says what we took and what changed
for Magic.

| Source | What we use | What changed |
| --- | --- | --- |
| [PPO](https://arxiv.org/abs/1707.06347) | The clipped ratio | One pass in batch order, with no advantage normalization |
| [GAE](https://arxiv.org/abs/1506.02438) | The advantage recursion | No discounting, and steps are same-seat decisions |
| [Magnetic mirror descent](https://arxiv.org/abs/2206.05825) | The KL pull toward a fixed reference | The reference is uniform over action types, then over actions |
| [Ataraxos](https://doi.org/10.1038/s41586-026-11036-y) | The combination: both KL terms, filter, schedules, categorical value, EMA | No learned setup, no ordered past moves by default, and a much smaller network |

The rules engine, viewer-safe observations, scoring of legal actions over game
objects, and paired evaluation were built for this project. The PPO-style
`Learning` rule remains as a control.

## Fidelity to the sources

`damped_policy_loss` in `manabot/training/updates/objective.py` owns the
objective and `update_damped_iteration` in
`manabot/training/updates/damped_policy.py` applies it; recipes select
`DampedPolicyLearning(gradient="damped_policy")`. Historical `ataraxos_move`
regimes are rejected and need their pinned source; frozen evidence keeps the
old tag. Per retained observation the policy loss is the negative clipped-ratio
advantage surrogate plus `collection_kl * KL(current || behavior)` and
`tau * KL(current || magnet)`, summed over all legal offers, plus
`reference_forward_kl * KL(magnet || current)` when that weight is nonzero,
plus `logit_z_loss * logsumexp(logits_legal)²` on policy logits when that
weight is nonzero (`categorical_wdl` value logits are excluded). Advantages use
signed expected outcomes with their own lambda. Outcome targets are three-way
lambda mixtures stored in **loss, draw, win** order with one-hot terminals; the
critic gets cross-entropy, equally weighted with the policy loss. The scalar
ablation uses squared-error lambda returns instead. Only current logits receive
gradients: behavior, references, estimates and targets are detached; the
shared encoder receives both losses.

Collection freezes learner weights within each batch; complete-game closure
finishes games before updating, while an exact-quota game may span updates. One epoch still changes parameters between
minibatches, so per-action ratios remain necessary. No replay buffer,
trajectory ratio product or state-occupancy correction is implemented.
Filtering changes the training-state measure, as in the source, and
advantages are not renormalized after filtering. Truncation fails rather than
becoming a draw; opponent actions are traversed, not trained on.

Optional controls: `filter_scope="actor"` keeps all critic rows;
`snapshot_critic_scope="all"` keeps all positive-weight snapshot rows for the
critic under `filter_scope="actor_critic"`, and `snapshot_value_lambda` sets a
separate value-target lambda for snapshot trajectories;
`policy_lambda_clock`/`value_lambda_clock` select a credit-assignment clock
(`"decision"`, `"own-turn"`, `"phase-segment"`, `"game-turn"`, `"non-pass"`);
`selection_lambda_clock` + `selection_lambda` decouple filter ranking from the
policy trace; `filter_stratify="action_type"` filters within each
`(source, action_type)` subgroup; `advantage_scale` scales only the clipped
policy surrogate;
`behavior="ema-self"` collects and bootstraps with averaged weights
([protocol](../experiments/reports/ataraxos-omitted-controls.md)). EMA evaluation
outputs are selected explicitly at arena registration.

### Fidelity table

| Technique / source | Implementation | Boundary |
| --- | --- | --- |
| S3.4 eq. (6), clipped surrogate | `damped_policy_loss`; both clipping branches tested | Same loss |
| Both reverse KLs, S3.4 | Exact legal-support sums against saved behavior and magnet | Finite legal log support required; rounded zeros counted, no smoothing |
| Forward-KL floor (not in the source) | `reference_forward_kl * KL(magnet ‖ current)` over legal offers of retained rows | Departure, default 0: the reverse KL's pull vanishes at a locked choice |
| Policy-logit z-loss (PaLM; not in the source) | `logit_z_loss * logsumexp(logits_legal)²` on retained actor rows (policy logits only; `categorical_wdl` value logits excluded) | Departure, default `1e-4` on `DampedPolicyLearning` (`0` in `damped_policy_loss`): pins the shift-invariant gauge of legal policy logits |
| Kickstarting (Schmitt et al., 2018) | `Kickstart` on `DampedPolicyLearning` + `SelfPlay.teacher`: decaying `KL(π_teacher ‖ π_student)` (plus optional value distillation) on trained rows | Opt-in, default off (`None`); exact zero past fade horizon stops teacher inference |
| Magnet, S3.4 | `reference_distribution`, action-type uniform by default; uniform-offer control | MTG action types replace piece-then-move groups |
| Scalar advantage, S3.4 | Transition-end GAE, gamma=1, lambda=.5; detached collection values | Learner decisions replace same-player positions |
| Outcome estimator, eq. (5) | Vector lambda=.8, terminal one-hot, paused-tail bootstrap | Loss/draw/win storage order is a permutation |
| Value representation, S3.4 | Categorical head with CE | Scalar MSE is an explicit ablation |
| Filtering, S3.4/Table S7 | Inclusive .75 quantile and .01 minimum; ties included | Torch linear quantile; source interpolation unspecified |
| Optimizer damping, Table S7 | Adam, clip=.2, collection KL=.1, max norm=.267, value weight=1 | Adam betas .9/.999, epsilon 1e-5 (source unspecified) |
| Schedules, Table S7 | LR clip(.5 / iteration^1.1, 5e-6, 1e-4); tau=.05 / iteration^.3 | One-based iterations; no elapsed-budget substitution; optional LR warmup for trained weights |
| Batch reuse, S3.4 | One epoch, increasing timestep batches, no shuffle | CPU streams replace 202-step GPU batches of 1536 |
| EMA, S3.4 | `ema=0.99` and `ema_warmup=True` by default on `DampedPolicyLearning` (`min(ema, (1 + n) / (10 + n))` per outer iteration, including empty filter); parameters averaged, buffers copied | Departure from .999 to match per-update cadence (~69-update half-life, 100-update window); initialized from learner, warm forks inherit EMA age; evaluation output by default, `behavior="ema-self"` opts in |
| S3.3 setup learning | Not implemented | MTG has no learned setup |
| S3.5 belief, S3.7 search | Outside this trainer | See [beside the loop](../README.md#beside-the-loop) |
| S3.6 network scale | Semantic Agent, small width, float32 on CPU or one GPU | The paper uses an 8-layer width-384 network on GPUs |

**Unresolved source details:** Adam epsilon/betas, iteration origin, EMA
initialization, quantile interpolation and exact bootstrap pseudocode at a
collection boundary. The choices above are explicit implementations, not
recovered details. Supplement S5–S7 recipes are not blended in; DeepNash's
R-NaD is not implemented. Departures also include the value token as a local
choice and missing ordered past-move inputs. Attention is pre-normalized, as
the paper specifies, in a model with
[`stream_norm`](observation-and-model.md#one-scale-for-every-stream); a model
without the field keeps the historical post-normalization.

Before any scientific comparison of PPO, categorical and scalar move learning,
freeze a protocol, independent seeds, budgets, world and code identities,
held-out paired deals with both seat/deck assignments and the raw/EMA choice;
keep all failures and compare overlapping cost intervals. The technique
inventory is [ataraxos-technique-screen](../experiments/reports/ataraxos-technique-screen.md);
ablations are in [ataraxos-mtg-ablations](../experiments/reports/ataraxos-mtg-ablations.md).

## Where the code lives

[Training loops](training-loop.md) names the maintained updates and lists
each piece they are made of as a public function.

| Step | Code |
| --- | --- |
| Iteration loop, EMA, checkpoints | `self_play` in [`training/loops/self_play.py`](../manabot/training/loops/self_play.py) |
| Play and batch boundaries | `open_collector` and `collect` in [`training/rollout/collection.py`](../manabot/training/rollout/collection.py) |
| Advantages and value targets | [`compute_batch_targets`](../manabot/training/updates/targets.py); clock counters in [`clock_counter`](../manabot/policy/credit_clock.py) |
| Damped objective | `damped_policy_loss`, `minibatch_objective` in [`training/updates/objective.py`](../manabot/training/updates/objective.py) |
| Loss terms | `clipped_surrogate`, `reverse_kl`, `forward_kl`, `policy_logs_and_partition`, `squared_value_loss`, `categorical_value_loss` in [`backends/torch/rl.py`](../manabot/backends/torch/rl.py) |
| Gradient step, EMA | `gradient_step`, `update_ema` in [`backends/torch/learner.py`](../manabot/backends/torch/learner.py) |
| Update rule | `update_damped_iteration` in [`training/updates/damped_policy.py`](../manabot/training/updates/damped_policy.py); the PPO control `update_iteration` in [`training/updates/ppo.py`](../manabot/training/updates/ppo.py) |
| Filter, cast-timing telemetry and per-source diagnostics | [`select_sources`](../manabot/training/updates/selection.py), [`fresh_critic_brier`](../manabot/training/updates/selection.py), [`cast_timing`](../manabot/policy/cast_timing.py) |
| Offline clock and filter probe | [`scripts/credit_assignment_probe.py`](../scripts/credit_assignment_probe.py), [`eval/credit_assignment_probe.py`](../manabot/eval/credit_assignment_probe.py) |
| Offline real-game value lens | [`scripts/run_value_lens.py`](../scripts/run_value_lens.py), [`eval/value_lens.py`](../manabot/eval/value_lens.py) |
| Magnet | `reference_distribution` in [`policy/prepare.py`](../manabot/policy/prepare.py) |
| Defaults | `DampedPolicyLearning` in [`training/learning.py`](../manabot/training/learning.py), `SelfPlay` in [`training/loops/self_play.py`](../manabot/training/loops/self_play.py) |
| Behavior pinned by tests | [`tests/training/test_credit_assignment.py`](../tests/training/test_credit_assignment.py) |
