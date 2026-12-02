# Manabot

Manabot is a project to train superhuman
[Magic: The Gathering](https://magic.wizards.com/) bots. A manabot learns by
playing itself: it sees only what a player would see, chooses among the legal
actions, and finds out who won when the game ends. Nobody tells it which plays
were good, and three things make that hard:

- **The opponent learns too.** The best play depends on a policy that keeps
  changing, so a good win rate against the latest self says little.
- **Actions aren't a fixed list.** A legal action can name any object in play,
  so the network scores what's offered rather than filling a fixed output layer.
- **Cards change the rules.** Each pairing of decks is close to its own game,
  and a new card can add a rule.

> **Built with two companion projects from Loopflow Studio:**
>
> - **[Loopflow](https://github.com/loopflowstudio/loopflow)** is how
>   coding agents are coordinated to write the code.
> - **[Etude](https://github.com/loopflowstudio/etude)** launches training and evaluation
>   runs and tracks what they record.

- [The system](#the-system)
- [What it trains on now](#what-it-trains-on-now)
- [How a manabot learns](#how-a-manabot-learns)
- [How strength is measured](#how-strength-is-measured)
- [Contracts the code enforces](#contracts-the-code-enforces)
- [Beside the loop](#beside-the-loop)
- [Scale](#scale)
- [What we know](#what-we-know)
- [Not built yet](#not-built-yet)
- [Quickstart](#quickstart)
- [Experiment data](#experiment-data)
- [Guides and map](#guides-and-map)

## The system

![The rules engine sends each seat's view to the policy network, which returns a chosen action. Decisions and results go to the learner, which sends new weights to the network. Checkpoints go to evaluation, which never feeds back into training.](docs/images/system.svg)

- **The rules engine** (`managym/`, Rust; `import managym` in Python) runs full
  games of Magic, many at once, deterministically from a seed. It owns card
  meaning, match state, legality, decisions and Commands, committed events,
  viewer-safe observations, replay, exact forks and the hidden-hand domain. It
  plays forced choices itself and never chooses among a learner's legal
  actions. Every card is one Rust function in the engine's own rules types, so
  a new card is content and new behavior is a new rules variant, never
  card-specific logic ([the rules engine](docs/engine.md)).
- **The policy network** (`manabot/model/`) embeds every visible object,
  including what each card *does*, mixes them with attention, and scores each
  legal action with the objects it names through one action head. A value
  head predicts the outcome
  ([observations and the policy network](docs/observation-and-model.md)).
- **The learner** (`manabot/training/`) turns finished games into one weight
  update per batch ([how a manabot learns](docs/learning.md)).
- **Evaluation** (`manabot/eval/`) measures strength on held-out deals from
  outside the loop. Its scores never enter the loss
  ([evaluation](docs/evaluation.md)).

Two more pieces sit around the loop. **Academy** (`managym.academy`, with its
client source in `academy/ui/`) is the browser UI for inspecting a bot or a
replay by hand; it ships in the `managym` wheel, owns transport, drafts and
presentation, reconstructs no rules meaning, and nothing in training depends
on it ([Academy](docs/academy.md)). **Etude** launches remote
training and evaluation and records what they produce; the machine is chosen
at launch, never in the experiment ([training](docs/training.md#remote-training)).

Inside `manabot/`, `sim` runs games and registered players, `eval` scores and
rates, `training` learns, `experiment` declares and executes comparisons, and
`infra.identity` owns canonical byte identities. Imports follow one direction:
manabot imports managym and never Academy; managym, Academy included, never
imports manabot or Torch; and `manabot.sim` imports none of `eval`,
`training`, `experiment` or `reports` (`tests/test_package_boundaries.py`
enforces all of it). Academy's trained opponents come from manabot through an
installed entry point, so they appear when manabot is installed and Academy
runs without it. A checkpoint keeps loading as
cards are added, bound by name to what it reads
([compatibility](docs/observation-and-model.md#running-a-checkpoint-on-a-later-revision)).

## What it trains on now

Training uses *Avatar: The Last Airbender* Limited. The engine defines every
card in the set as a typed rules program. Across all sets,
[443 cards are eligible for deck entry](managym/src/cards/pool.rs).
Training draws both seats of each game at random
from real trophy decks: 134 seven-win Premier Draft lists admitted whole from
the [17Lands public dataset](https://www.17lands.com/public_datasets) (CC BY
4.0), built by [`experiments/tla_corpus.py`](experiments/tla_corpus.py) and
frozen in the pilot's corpus and
[regime](https://github.com/loopflowstudio/manabot/blob/ac601834d/experiments/regimes/tla-trophy-213-v10.json)
([protocol](experiments/protocols/tla-trophy-213-v10.md)).

The pilot's question is whether the recipe learns on a population of real
decks at all. Its first run learned for five updates before a capacity limit
stopped it, and no trained checkpoint on this population exists yet
([pilot evidence](experiments/reports/tla-trophy-pilot.md)). The curriculum questions
that follow, which matchups, opponents and mix of self-play to learn from, are
in the [research program](manabot/RESEARCH.md). Earlier runs trained on one
fixed matchup, [UR Lessons versus GW Allies](content/DECKS.md), which the older
reports and the local evaluation check still use.

## How a manabot learns

![One training iteration: play, assign credit, filter and update, then repeat with new weights. Weights also feed an EMA, checkpoints and evaluation, which never feed back into the loss.](docs/images/learning-loop.svg)

The only feedback is who won. Each iteration has four steps:

1. **Play.** Many games step in lockstep so inference is batched, and one
   network plays them. By default both seats learn.
2. **Assign credit.** The game result becomes a per-decision advantage and a
   value target, computed once with generalized advantage estimation.
3. **Filter.** Only decisions with the largest advantages, about a quarter of
   the batch, stay in the update.
4. **Update.** One pass of a clipped policy gradient, regularized toward both
   the policy that played the batch and a fixed reference policy. The batch is
   then discarded.

An EMA of the weights and annealed step sizes complete the recipe. Each piece
has a source and is a separate switch we test on Magic rather than adopt on a
paper's authority ([influences](docs/learning.md#influences)). Reward is win
or loss only: shaped rewards bought nothing over it
([exp-04](experiments/reports/exp-04-potential-shaping.md)).
[How a manabot learns](docs/learning.md) walks each step down to the code.

## How strength is measured

Two players meet on the same seeded deal four times, swapping decks and seats,
and only finished, replay-verified games count. Uncertainty resamples whole
deals. A rule-based `heuristic` bot and frozen checkpoints anchor the scale,
ratings are fit across the whole population, and a verified tactics suite and
bounded attacks probe what a win rate hides ([evaluation](docs/evaluation.md)).

Most runs are exploratory. A result cited as a finding commits its question,
method and cost cap to git before the run and decides what it means after
reading the data, and claims about a method need independent training seeds.
Refutations stay on the record
([experiments](docs/experiments.md)).

## Contracts the code enforces

**One rules authority.** Only managym commits a state transition. A transition
is `(revision N, decision N) + Command(expected=N) → committed events +
revision N+1`; a Command against another revision fails closed
(`SemanticError::StaleRevision`). Academy, a person or a manabot selects a
Command; none patches state, invents legality or re-derives what a viewer may
see. Academy's live play still lowers its protocol-v1 `Command` to a
positional `step` through `DecisionContext.action_by_offer`; the semantic
`DecisionFrame` / `Command` / `TransitionReceipt` contract in
`managym/src/decision.rs` is the engine API, not yet Academy's wire path
([experience protocol v1](protocol/experience-protocol-v1.md)).

**Forced decisions are played by the engine.** A decision reaches a player
only with at least two legal actions (`skip_trivial`, on everywhere). Every
decision count in this repository excludes forced choices.

**Observations are viewer-safe at the source.** `Observation::for_player`
holds everything one seat may see and nothing else; legal actions appear only
in the chooser's view; decklist disclosure lives on the game
(`GameSetup.decklists`, resolved to `GameState.disclosure`).
Viewer-equivalent states produce byte-identical observations. The policy
tensor, the LLM text and the learning tokens all derive from the same
observation, and a mechanic reaches all three in the change that adds it
([observations](docs/observation-and-model.md)).

**Identity is typed.** An `ObjectId` names one appearance of an object in one
zone and fails after a zone change; a `CardId` names the physical card and
follows it. An action index is valid only in one decision epoch. Checkpoints
bind the named policy inputs they read. If the binding records exact decks, it also checks the
deck setup. Every durable value has a canonical serialization and digest
(`manabot.infra.identity`), and locators are not identity.

**Replay is exact.** A game regenerates from its deal seed, configuration and
Commands, and every pre- and post-state digest must match. RNG streams derive
from recorded seeds, so scheduling cannot select an outcome. Evaluation scores
only replay-verified terminal games
([forks, replay and determinization](docs/engine.md#forks-replay-and-determinization)).

**Branching is a full clone.** Search forks a `Game` by cloning it and steps
the clone; a rules-only witness checks the source is untouched. Determinized
search is named as such: separate perfect-information trees per sampled world,
aggregated at the root, with no claim to information-set consistency.

**Hidden information has one domain.** `managym/src/possible_worlds.rs` owns
the hidden-hand domain, the five-variant `WorldQuery`, compatible-deal weights
and materialization; `manabot.belief` owns probability over that domain.
Native hand minima and exact viewer-known library positions constrain both
world consumers ([library knowledge](docs/engine.md#remembered-library-positions)). A
query never reveals whether the actual hidden hand satisfies it, and empty
support is an explicit result.

**A recipe is a function.** An update learns from one batch, a loop keeps
playing and updating until it is done, and a recipe calls our loops with our
settings. A loop saves its learner atomically and resumes from that file when
it is run again, and writes raw and EMA checkpoints. Etude
launches, tracks, retries and evaluates a recipe; nothing else runs it.
Self-play refuses belief inputs; the trained model sees the current
observation only ([training](docs/training.md)).

**Evaluation never promotes.** A player is an immutable `PlayerRegistration`;
a rating belongs to one `EvaluationKey` (content suite, viewer
boundary, arena version, compute class) and never crosses it. Candidates play
the same deals with seats and decks swapped, uncertainty resamples whole
deals, and a seat-aware Bradley-Terry fit gives local Elo coordinates with
`heuristic` and frozen checkpoints as working anchors. No win rate, rating or
report promotes a checkpoint; scores never enter the loss.

**Findings decide after the data.** A result cited as a finding commits its
question, method and cost cap before the run and gives its recommendation, with
the reasoning, in the report; nothing fixes the verdict in advance. Everything
else is exploratory and says so. The training seed is the unit of evidence for
a method; refutations stay on the record.

## Beside the loop

These exist and run, and none of them is on the training path today.

- **Search players** (`manabot/sim/search`). `flat_mc.make_player` builds
  every kind from a spec: `search` (flat Monte Carlo over determinized worlds,
  no network), `determinized_puct` and `agent_puct` (one tree per sampled
  world, values as win scores, not information-set-consistent),
  `policy_search`, `value_greedy`, `value_search`, and `local_update`.
  `LocalUpdateTeacher` is the current search-improvement code: for one
  checkpoint it maximizes `Σ p(a)Q(a) − α KL(p‖uniform) − β KL(p‖base)` over
  rolled-out worlds, following Ataraxos supplement S3.7, and retains a
  replayable receipt ([local-update usage](manabot/README.md#local-update-search)).
  Worlds come from the compatible-deal prior, a learned sampler, or the small
  exact tracker. For closed-decklist games, `deck_worlds.closed_flat_mc_scores`
  materializes proposed opponent decks and pools flat Monte Carlo win rates
  ([closed-decklist beliefs and search](manabot/README.md#closed-decklist-beliefs-and-search));
  registered search players remain open-decklist only. None has shown a strength
  gain over the policy alone.
- **Beliefs** (`manabot/belief`). `managym/src/possible_worlds.rs` owns the
  hidden-hand domain; `manabot.belief` puts probability on it: `BeliefState`
  over one `PossibleWorldSpace`, a tracker fed by viewer observations, and the
  `AutoregressiveBeliefSampler`, which learns opponent hand counts from a
  frozen policy's games. The `collect_belief` and `train_belief` steps fit it
  on an immutable dataset (`experiments/belief.py` declares the bounded pilot
  as a policy job and a sampler job), and
  `uv run python -m manabot.reports.belief` scores a sampler by held-out joint NLL,
  Brier and calibration. For closed decklists, `UniformDeckBelief`, the
  EM `MixtureDeckBelief`, and `LearnedDeckBelief` propose opponent decks from
  viewer evidence. Consumers
  are search players and a demo seam only;
  `ActorCritic` has an optional belief channel that self-play rejects, and
  Academy's live belief tracking was removed. Detail:
  [search-and-beliefs.md at 055dddab1](https://github.com/loopflowstudio/manabot/blob/055dddab1/docs/search-and-beliefs.md).
- **Academy Study** (`academy/study_branch.py`, the replay page) forks a
  retained engine root, executes structured Commands on the clone, proves
  source and sibling isolation, and returns through a consuming receipt.
  Its decision evidence is fixture-served.
- **LLM players** ([evaluation](docs/evaluation.md#llm-players)) read the text
  observation and choose Commands through the same authority as everyone else.

## Scale

Training scale per agent, measured in **learner decisions**: the decisions
the learning policy made and trained on. Decisions with a single legal action
are played automatically and not counted, and neither are a frozen opponent's;
when both seats learn, both seats count. This unit does not depend on model size or batching,
unlike iterations or Adam steps, and does not depend on hardware, unlike
dollars or hours. We add a row when a run sets a new high.

| Agent | Date | Model | Parameters | Learner decisions | Decisions per iteration × iterations | Hardware |
|---|---|---|---:|---:|---:|---|
| first-light PPO ([report](experiments/reports/first-light-run-1.md)) | 2026-03 | width 64, no attention | not recorded | 262k | 512 × 512 | CPU |
| matched-cost PPO ([exp-03](experiments/reports/exp-03-distillation.md)) | 2026-07 | width 64, no attention | 50,306 | 5.8M | 2,048 × 2,850 | M4 Max |
| `small-26k` ([capacity](experiments/reports/model-capacity.md), [head-to-head](experiments/reports/head-to-head.md)) | 2026-10 | 64 wide × 2 attention layers | 188,482 | 13.3M | 512 × 26,000 | 1× L4 |
| `small-63k`, continued | 2026-10 | 64×2 | 188,482 | 32.3M | 512 × 63,000 | 1× L4 |
| `small-100k`, continued | 2026-10 | 64×2 | 188,482 | 51.2M | 512 × 100,000 | 1× L4 |
| scale ladder v1, one seat ([ladder](experiments/reports/scale-ladder.md)) | 2026-10 | 64×2 | not retained | 196.6M | 16,384 × 12,000 | 1× L4, $13.34 |
| MTG-183, ten Elemental decks, both seats ([protocol](experiments/protocols/elemental-183.md)) | 2026-10 | 64×2 | 196,482 | 331.2M | ≈55,700 (complete games) × 5,950 | 1× L4, four rental segments, $50 cap |

The parameter count of a 64×2 network depends on its inputs, not only its
width and depth. The card encoder's token vocabulary adds 64 parameters per
distinct learning token, card names among them, which is the 8,000 between the
two-deck and ten-deck runs. The fact encoder and the shared-effect encoder
each hold about 0.8M parameters in hash-bucket embedding tables, so
the current TLA recipe has 1,883,650 with the same 64×2 attention core.
The first two rows predate the current card pool and
encoding, so they record scale only. The one-seat ladder's $10 checkpoint
(151.6M decisions) scored 0.69 against the `heuristic` anchor and 0.70 as
Lessons against Allies; it was closed before its $50 tier once self-play
moved to learning from both seats, and MTG-183 is the two-seat run that
followed.

Learning-rate schedules currently count iterations, not decisions. The same
recipe run at a different batch size therefore decays at a different number
of decisions: about 18M for `small-100k` versus about 575M for the ladder recipe.

## What we know

All numbers belong to the revision and decks they were measured on
([comparing measurements](docs/evaluation.md#comparing-measurements-across-revisions)),
and most come from one training seed, so they guide the next experiment rather than settle a method.
Earlier findings are tabulated in the
[research program](manabot/RESEARCH.md#what-we-know).

- **One seed on ten decks kept improving for 331M decisions.** MTG-183 trained
  a 64×2 network from both seats on the ten-deck Elemental world (w13). Its
  score against the `heuristic` anchor on the full 10×10 deck grid rose from
  0.065 to 0.801 over 5,950 updates, and its rating from 525 to 1,248 Elo with
  the heuristic at 1,000. When the heuristic score flattened after update
  3,600, newer checkpoints still beat older ones: the endpoint scored 0.591
  [0.569, 0.612] against update 2,000 and 0.532 [0.511, 0.554] against update 3,600, with no
  significant intransitive triangles among 27 rated checkpoints
  ([protocol](experiments/protocols/elemental-183.md); rating report in
  `experiments/data/mtg183-rating/`).
- **Claude Haiku played that checkpoint to a draw.** Haiku 5.5 with high
  reasoning won 51 of 100 games against MTG-183's final policy, at $0.37
  per game and a median 1.4 seconds per decision
  ([Haiku versus MTG-183](experiments/reports/haiku-mtg183.md)).
- **The anchors are moving targets.** A rewrite of the `heuristic` bot took it
  from 18.3% to 62.0% as UR Lessons against MTG-183's update-1,750 checkpoint,
  and from 10.8% to 34.3% as each of the ten decks against its GW and UB seats,
  without slower decisions
  ([heuristic strength](experiments/reports/heuristic-strength.md)). Ratings are
  pinned to an anchor version, never compared across versions.
- **Learning from both seats replaced one-seat training.** The one-seat ladder
  reached 0.69 against the heuristic at $10
  ([scale ladder](experiments/reports/scale-ladder.md)); matched per learner decision
  over four seeds per arm, two-seat learning was no worse and reached the same
  score about 1.4× sooner
  ([seat comparison](experiments/protocols/seat-comparison-v1.md)).
- **Batching is the reliable speedup, and the smallest model kept up.** 64×2
  took 109–111 minutes at 4 streams and about 5 at 256; larger models showed no
  advantage at this horizon, on two seeds
  ([longer learning](experiments/reports/longer-learning-017.md)). Collection is 82.5%
  of training time ([training time](experiments/reports/training-time.md)).
- **The trophy population is untested.** The TLA pilot's initialization scored
  7–25 against the heuristic before its run stopped; there is no trained
  checkpoint on random real decks yet
  ([pilot evidence](experiments/reports/tla-trophy-pilot.md)).
- **Search and beliefs run end to end but add no strength yet**
  ([beside the loop](#beside-the-loop)).

## Not built yet

- **A trained agent on the trophy population.** The pilot's first run stopped
  at a permanent-capacity limit after five updates; its successor raises the
  capacity and recovers from oversized games, but hasn't run
  ([pilot evidence](experiments/reports/tla-trophy-pilot.md)).
- **The full trophy population.** The pilot corpus was frozen when 134 of
  1,000 sampled lists admitted; the current pool admits all 1,000, and no
  protocol or run uses the larger population yet.
- **Limited.** The long-term target is sealed and draft play: building decks
  from a pool, then piloting them. Piloting random trophy decks is the first
  half; nothing in the repository drafts or builds decks yet.

Not goals: a general-purpose Magic rules library independent of the training
worlds; natural-language parsing or LLM authority over legality at runtime;
multiplayer, general-sum play, Commander breadth or broad format legality; a
second semantic authority anywhere, even as a compatibility layer; claiming
that exact beliefs solve strategy fusion, or that one rating describes every
matchup.

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and a Rust toolchain. Development uses
CPython 3.13; the library also supports ordinary CPython 3.12.

```bash
git clone git@github.com:loopflowstudio/manabot.git
cd manabot
uv sync --locked --python 3.13 --extra dev
uv run --extra play maturin develop --release \
  --manifest-path managym/Cargo.toml --features python

uv run etude train manabot/recipes/local.py  # two-update local smoke
uv run python scripts/inspect_batch.py     # one real batch and how credit reaches each decision
```

For the training API below, use the
[Etude development dependency](docs/development.md#environment-and-commands).

The local smoke trains a small agent on CPU as a new
[Etude](https://github.com/loopflowstudio/etude) run, prints the run's id and
keeps its state and checkpoints under `~/.etude/track`. A recipe's device is a
field of its config (`--config '{"device": "cuda"}'`): the local and Elemental
recipes default to CPU, and `manabot/recipes/baseline.py` defaults to CUDA and
accepts only CUDA or MPS; its evaluation and search run on CPU. MPS is never
selected automatically: it was not faster than CPU in our measurements. MPS
training uses float32 and requires Torch 2.15 or newer. This makes no speed or
strength claim.
Training recipes are Python functions: ours in [manabot/recipes/](manabot/recipes/),
built from the settings in
[manabot/recipes/builders.py](manabot/recipes/builders.py), and one module per
current experiment in [experiments/](experiments/). The current recipe is
`uv run etude train manabot/recipes/elemental.py`, which starts the
run `elemental`; `--resume` carries that run on
after an interruption.
[docs/training.md](docs/training.md) covers running, monitoring and recovering
runs, and [manabot/README.md](manabot/README.md) covers the package.

There is also a local browser app, Academy, for playing one game against a
bot or stepping through a replay. It is for inspecting what a bot does, not a
way to play Magic. Outside a checkout, install and launch it with uv; it needs no manabot,
Torch, Node or Rust:

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: 'managym[academy]'
uv run --no-project managym academy                                  # opens http://127.0.0.1:8000; Ctrl-C stops it
uv run --no-project managym play --opponent ./my_bot.py:choose       # play against any Python policy or callable
uv run --no-project managym play --opponent ./checkpoint.policy.json # play against a saved PolicySpec JSON
uv run --no-project managym watch --bot1 ./my_bot.py:choose --bot2 heuristic
```

From this checkout, `./scripts/play` runs it with hot reload and your trained
checkpoints in the Opponent menu. [Running Academy](docs/academy.md#running-academy)
covers launching, replays, and troubleshooting, and
[independent Python policies](docs/academy.md#independent-python-policies)
documents the framework-free `managym.policy.Policy` and `managym.bots`
entry-point contracts for plugging external models into Academy.

For an engine-only project, start with [installing managym](docs/engine-python.md).
For training, see [installation and dependency choices](docs/development.md#install).
The release guide also covers supported platforms and CPU/CUDA selection.
The [0.2.2 release notes](release/v0.2.2/NOTES.md) cover the separate engine
package; the [0.2.1 notes](release/v0.2.1/NOTES.md) cover CPython 3.12/3.13
support and collector API migrations. The historical
[0.2.0 release](https://pypi.org/project/manabot/0.2.0/) requires CPython 3.12.

## Experiment data

Every number above traces to a report in [experiments/](experiments/README.md)
and the files behind it. Reports are in git; the result files are not.
[`experiments/data.manifest.json`](experiments/data.manifest.json) records
each file's path, size and SHA-256, and the bytes live once per digest in the
team's R2 store, so a checkout is small and a report's evidence is still exact:

```bash
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg183-rating   # one report's files
uv run --extra artifacts python -m manabot.data fetch                                  # everything
```

`fetch` needs the `R2_*` credentials from Doppler `manabot/prd` (prefix the
command with `doppler run -p manabot -c prd --`), verifies every digest and
refuses to overwrite a file whose bytes differ. Training and evaluation runs
themselves are tracked by [Etude](https://github.com/loopflowstudio/etude):
`uv run etude report experiments/ --source r2://manabot/jobs --serve` renders
every experiment's curves and matches from the job store, and
`uv run etude eval experiments/elemental.py --source r2://manabot/jobs` plays
whatever matchups a report still wants. How a question becomes a report, and
what makes a result count, is in [experiments](docs/experiments.md).

## Guides and map

Each part of the system has one guide, written the same way: what it does, one
worked example, the key terms with the code that implements them, then what we
know and where the code lives.

| Guide | What |
|---|---|
| [engine.md](docs/engine.md) | The rules engine: one decision, forced choices, who chooses, observations, forks, replay, cards as programs, decks, worlds |
| [observation-and-model.md](docs/observation-and-model.md) | What the policy sees, how it scores legal actions and estimates value, the policy input layout |
| [learning.md](docs/learning.md) | How a manabot learns: play, batch boundaries, credit assignment, filtering, the loss, reading a run, down to the code |
| [evaluation.md](docs/evaluation.md) | One deal, what counts, anchors and ratings, verified tactics, frozen-policy attacks, LLM players, shared inference, card data |
| [experiments.md](docs/experiments.md) | How a question becomes a report: the claim rules, a worked example, failures worth reading, declaring a comparison |
| [training-loop.md](docs/training-loop.md) | Training loops: the damped policy and PPO updates we maintain, the pieces they are made of, and a complete self-play loop to copy |
| [training.md](docs/training.md) | Running training: recipes, remote training, monitoring, numerical health, recovery, game failures |
| [experiment-metrics.md](docs/experiment-metrics.md) | Metric definitions the experiment reports read |
| [workflows.md](docs/workflows.md) | Wave responsibilities, Coverage loops and experiment execution boundaries |
| [development.md](docs/development.md) | Environment, validation by change area, CI, releases, clean-machine play, retained evidence |
| [academy.md](docs/academy.md) | The browser UI: installing and launching it, playing and replays, launch troubleshooting, the shared decision surface, presentation, trained challengers, the proof gate |
| [arena-export.md](docs/arena-export.md) | Shared MTG Arena GRE log writer (`managym.arena_log`), engine recording export, card ID conventions, and pinned-reader limits |
| [pro-games.md](docs/pro-games.md) | Premiere on-camera pro-game catalog, chatter, state-authoritative transcripts, and Arena log compilation (`content/pro_games/`, `manabot.pro_games`) |

| Path | What it is |
|---|---|
| `managym/` | Rust rules engine, vectorized env, and PyO3 bindings ([README](managym/README.md)) |
| `manabot/` | Agents: models, training, search, beliefs, evaluation, verification ([README](manabot/README.md)) |
| `experiments/` | Experiment modules, their reports, and data |
| `content/` | Deck lists, card content notes, and the premiere pro-game corpus (`content/pro_games/`) |
| `conformance/` | Active rules and replay fixtures; [historical corpora in S3](docs/development.md#retained-evidence-and-archived-corpora) |
| `docs/` | The guides above and their diagrams |
| `paper/` | A working paper draft |
| `deploy/` | Hosted service deployment |
| `managym/academy/`, `academy/ui/`, `protocol/` | Local browser UI for testing a bot by hand and reviewing replays: the server shipped in the `managym` wheel and its client source; `protocol/` holds its [wire protocol](protocol/experience-protocol-v1.md) and schemas |
| `.lf/` | Loopflow Waves (`.lf/wave/`), chapters and prompts that organize agent work |

## Development

Read [TESTING.md](TESTING.md) before running checks. Never intentionally induce
load for testing.

```bash
# Rust (CI runs cargo test in debug, so validate in debug before landing)
cd managym && cargo fmt --check && cargo clippy --all-targets --all-features -- -D warnings && cargo test && cd ..

# Python
uv run --extra dev pytest tests/
```

Contributor and agent conventions are in [AGENTS.md](AGENTS.md). Package style
guides are in each package README.

## Names

- **manabot**: the bot and the Python library. You train *a* manabot.
- **managym**: the rules environment the bot lives in.
- **Academy**: the local bot-testing UI (`managym.academy`, started with
  `uv run --no-project managym academy`; client source in `academy/ui/`).
- **Etude**: the separate system that launches and records experiments
  ([`loopflowstudio/etude`](https://github.com/loopflowstudio/etude)). Older
  documents also use *Etude* and *Fantasia* for this project.
- **Loopflow**: the agent development tool
  ([`loopflowstudio/loopflow`](https://github.com/loopflowstudio/loopflow)).

## Licence

Manabot is licensed under the [MIT licence](LICENSE).

Manabot is an independent research project and unofficial Fan Content
permitted under the Wizards of the Coast
[Fan Content Policy](https://company.wizards.com/en/legal/fancontentpolicy).
Not approved or endorsed by Wizards. Magic: The Gathering and its card names
are property of Wizards of the Coast LLC.
