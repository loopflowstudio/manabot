# Manabot

Manabot is an open-source research stack and building-block library for **Magic: The Gathering** agents — released as two paired Python packages (`0.3.3`, CPython 3.12–3.13, MIT):

- **`managym`** — a deterministic Rust rules engine (`1,569` playable cards across real Limited sets, typed card rules-program tokens, viewer-safe CSR tensor batches, exact BLAKE3 replay) and the local **Academy** browser UI. Importing `managym` does not import PyTorch, Gymnasium, or initialize CUDA — independent agents like [jace](https://github.com/ryansaxe/jace) build directly on it.
- **`manabot`** — the reference self-play RL stack, belief and search modules, crossed-paired-deal evaluator, and open [experiment ledger](experiments/ledger.tsv) (every promoted win and rejected detour recorded in the open).

Essays and project notes live at [manabot.gg](https://manabot.gg), live curves and reports publish at [lab.manabot.gg](https://lab.manabot.gg), and community discussion lives in the [Discord](https://discord.gg/f2YkMKequu).

> [!NOTE]
> **Where things stand:** A self-play policy trained for **$7.76 on a Colab L4** (~514k games across `7,859` *Avatar: The Last Airbender* Premier Draft trophy decks) beats our fast (`4.4 µs`) Rust heuristic **65.6%** of the time (**89.0%** vs. the earlier heuristic). That is proof of life — not yet a strong human drafter, and the hardest problems are still wide open below.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.svg">
  <img alt="Manabot architecture: managym Rust rules engine feeding Academy, manabot, and external bots." src="docs/images/overview-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
  <img alt="Measured baselines: cross-set FDN+TLA retention curves and mirror search vs PUCT and oracle hands." src="docs/images/results-light.svg">
</picture>

## Quick start

Play against a bot, watch bot-vs-bot matches, or step through replays locally in **Academy** (Apple Silicon macOS 14+ or Linux x86-64, CPython 3.12–3.13; no Torch, Rust, or Node required):

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python --only-binary :all: 'managym[academy]'
uv run --no-project managym academy
```

Plug any Python callable `(obs) -> int | probs`, `managym.policy.Policy`, or saved `PolicySpec` JSON straight into the engine and Academy ([independent Python policies](docs/academy.md#independent-python-policies)):

```bash
uv run --no-project managym play --opponent ./my_bot.py:choose --decklists closed
uv run --no-project managym watch --bot1 ./my_bot.py:choose --bot2 heuristic
uv run --no-project managym academy replay games.jsonl
```

Or step `managym` directly from Python (no Academy or Torch):

```python
import managym

decks = [
    managym.Deck({"Mountain": 24, "Lightning Bolt": 16}).player(),
    managym.Deck({"Forest": 24, "Llanowar Elves": 16}).player(),
]
env = managym.Env(seed=7, player_policies=("agent", "heuristic"))
obs, info = env.reset(managym.GameSetup(decks, decklists="closed"))
while not env.is_game_over():
    actions = obs.action_space.actions  # variable-length legal offers (>= 2)
    obs, reward, terminated, truncated, info = env.step(0)
```

## Open research problems

Magic is a deterministic, replay-verifiable lab for executable card rules, recurring set shifts, hidden hands and unknown decks, and coupled multi-stage decisions. Most of the bottlenecks where a sharper approach can clearly beat our baseline converge on learning a reliable, long-horizon value function *V(s)* under hidden information:

- **Long-horizon value and patience:** Early mid-game value ordering was near noise, per-decision decay starves patience (`Pass priority` retained `16.8%` vs. `73.1%` terminal moves), and our standing policy still drops 75% of transitions and plays memoryless despite engine decision-memory support.
- **Search and behavioral beliefs:** Magnetic-mirror search gains `+12.5` to `+17.4` points (`+22.7` with oracle hands), beating 1,024-sim PUCT, yet runs at `0.9–3.5 s/decision` on CPU and is not closed back into self-play. Our conditional hand predictor beats shuffled same-turn observations by only `0.014` nats/card — reading what an opponent *chose not to do* is barely scratched.
- **Drafting and deckbuilding:** `managym.format` provides realistic booster pack collation (`BoosterCollation`), Limited/Constructed legality, and batched NumPy masks ([docs/deck-building.md](docs/deck-building.md)), but no agent drafts an 8-seat pod or builds a 40-card deck yet; evaluating candidate builds with full rollouts is prohibitive without a trustworthy single-call *V*.
- **Cross-set transfer without forgetting:** Reading card rules programs without opaque IDs jumped zero-shot cluster accuracy from `0%` to `91.7%` in a probe, yet our TLA champion fell `65.6% → 45.5%` zero-shot on *Foundations*, and FDN-only training forgot TLA (`26.9%`).
- **Evaluation under high variance:** Magic's compressed Elo band and slow human game rate make crossed paired deals, declared format/compute classes, and replay verification essential ([docs/evaluation.md](docs/evaluation.md)).

## Selected reports & open ledger

Failed experiments are part of the record — every promoted win and rejected idea lives in [experiments/ledger.tsv](experiments/ledger.tsv) (fetch retained artifacts via `uv run --extra artifacts python -m manabot.data fetch`). Highlights:

- [TLA Colab self-play (`tla-v1`)](experiments/reports/tla_trophies_colab.md) · `$7.76` on a 2-slot L4 reaches `65.6%` vs. `native-v4` (`89.0%` vs. `native-v3`)
- [Multi-set FDN vs. FDN+TLA](experiments/reports/fdn_vs_fdn_tla.md) · joint training keeps both sets `>62%` while single-set fine-tuning forgets TLA (`26.9%`)
- [Magnetic-mirror search](experiments/reports/search-mirror.md) · `+12.5` to `+17.4` over raw policy (`+22.7` oracle), ahead of PUCT-1024 at lower cost
- [Own-turn trace decay](experiments/reports/tla_turn_lambda.md) · how per-decision `λ` starves `Pass priority` (`16.8% → 27.5%` when counting own turns)
- [Auditing the heuristic](experiments/reports/heuristic-strength.md) · fixing a self-bolting benchmark (`Lightning Strike` to own face 21×/100g) lifted it `18.3% → 62.0%`

## How it works

<a id="contracts-the-code-enforces"></a>
### Architecture

- **Rust rules engine (`managym`):** A continuation-based state machine (`Decision` + `GameState`) where `managym` is the sole rules authority. Trivial single-action choices are skipped universally (`skip_trivial=True`, folding indistinguishable offers so every surfaced decision has ≥ 2 distinct legal choices). `Observation::for_player` strips hidden hands, library order, and closed opponent decklists at the source; full-clone search forks share [`PossibleWorldSpace`](managym/src/possible_worlds.rs), BLAKE3 digests verify every replay bit-for-bit, and GIL-free `VectorEnv` packs variable boards straight into v11 CSR tensor batches.
- **Policy and value network (`manabot`):** Reads v11 CSR batches with no hand-coded card-ID table ([docs/observation-and-model.md](docs/observation-and-model.md)). Each card's typed rules program (`catalog_tokens()`, emitted directly from the Rust card definitions) is encoded by a GRU, combined with zone/state features, and mixed across live board/hand/stack objects via packed self-attention (`QK-RMSNorm`, `stream_norm`; `w160l8` anchor through `w384l8` ~25.3M params). Variable-length legal actions are scored through `focus_film` conditioned on each action's target `ObjectId`s, paired with a categorical WDL value head. PyTorch (CUDA/CPU/MPS) is the training and reference backend; Apple Silicon MLX ([manabot/backends/mlx.md](manabot/backends/mlx.md)) provides a forward-only Metal evaluation path over the same `Prepared` contract and `.safetensors` checkpoints.

### How a manabot learns

Self-play uses **terminal win/loss/draw outcome only** (no reward shaping) across four steps ([docs/learning.md](docs/learning.md), [docs/training-loop.md](docs/training-loop.md)):

1. **Collect:** Step 256 vectorized two-seat streams in lockstep until `complete-games` closure in `bf16` (or `float32` on CPU/MPS).
2. **Assign credit:** Compute same-seat GAE against categorical WDL value targets (own-turn trace decay is under active study to prevent per-decision discounting from starving `Pass priority`).
3. **Filter:** Keep only the top quartile of positive advantages (`advantage_quantile=0.75`, `min_advantage=0.01`) for policy updates, focusing capacity on high-leverage turns.
4. **Update:** Apply clipped damped policy gradient regularized toward both the behavior policy and an action-type-uniform reference (`tau_scale=0.1`), plus policy-logit z-loss (`1e-4`), for 1–2 epochs (`minibatch_rows=256`), then discard the batch.

Scored evaluations run crossed 4-leg paired deals (swapping seats and decks on identical RNG deals) with Bradley-Terry Elo and replay verification ([docs/evaluation.md](docs/evaluation.md)).

### Beside the loop

- **Search players** (`manabot/sim/search`, `managym.search`): flat Monte Carlo, determinized PUCT, and magnetic-mirror / local-update search ([manabot/README.md#local-update-search](manabot/README.md#local-update-search)).
- **Beliefs** (`manabot/belief`): `AutoregressiveBeliefSampler` over `PossibleWorldSpace`, plus closed-decklist deck and hand predictors ([manabot/README.md#closed-decklist-beliefs-and-search](manabot/README.md#closed-decklist-beliefs-and-search)).
- **LLM players** ([docs/evaluation.md](docs/evaluation.md)): read viewer-safe text observations and submit semantic `Command`s through the same rules authority.

### Scale

| Surface | Current state |
| --- | --- |
| **Card coverage** | `1,569` playable cards (`1,726` total definitions across `142` set files): **TLA** (`347` Limited), **FDN** (`517` + `16` SPG), **FRA** (`285` + `10` SPG), **VOW** (`179`, in progress) |
| **Comprehensive Rules ledger** | `278` worked examples from the 2026-11-06 CR ([`cr_examples.jsonl`](managym/tests/fixtures/cr_examples.jsonl)): `138` tested, `84` needing mechanics, `56` out of scope |
| **Standing anchor (`tla-v1`, `w160l8`)** | `2,000` updates (~514k games, `95.5M` decisions, `$7.76` on 2-slot L4): **`65.6%`** vs. `native-v4` (`4.4 µs`), **`89.0%`** vs. `native-v3` |
| **Aligned `bf16` (`tla-v2`, `w160l8`)** | Beat `tla-v1` `54.69% ± 3.23` at `u400` in `1.38` fewer active L4 hours (`8.85 h` vs. `10.23 h`) |
| **Standing recipe (`tla-v4`, Scene `W384L12_P6`)** | Scene Transformer (`width=384`, `heads=6`, `depth=12`, `program_depth=6`, RMSNorm + SwiGLU, `bf16`, 1 epoch, EMA checkpoints); direct equal-time check vs. `tla-v2` pending ([promotion ledger](manabot/recipes/tla_trophy.md)) |

### Built with Loopflow & Etude

- **[Loopflow](https://github.com/loopflowstudio/loopflow)** drives the repository's structured engineering and research workflows (`.lf/graphs/`, `.lf/skills/`, [docs/workflows.md](docs/workflows.md)) — including card-implementation batches (`coverage`), engine and training performance loops (`engine-performance`, `experiment-performance`), and end-to-end `experiment` cycles.
- **[Etude](https://github.com/loopflowstudio/etude)** launches, budgets, and fingerprints every training and evaluation trial — hashing tracked source identity, managing Colab and rented GPU jobs, and publishing live curves to [lab.manabot.gg](https://lab.manabot.gg) alongside [experiments/ledger.tsv](experiments/ledger.tsv) ([docs/experiments.md](docs/experiments.md)).

## Building on `managym` & contributing

Dependencies flow strictly one way (`managym.academy` → `managym`, `manabot` → `managym`). Three clean places to start hacking:

- **Write a bot:** install `managym` alone, implement `(obs) -> int | probs`, and test it in Academy (`managym watch --bot1 ./my_bot.py:choose --bot2 heuristic`).
- **Implement cards or rules:** inspect missing cards for any set with `uv run python scripts/cards/coverage.py report --set vow --missing` (see `.lf/skills/` for the card-implementation and experiment workflows).
- **Run an experiment:** read [manabot/RESEARCH.md](manabot/RESEARCH.md) and [docs/experiments.md](docs/experiments.md), then launch locally or on a rented GPU with `uv run etude train ...`.

## Documentation

| Guide | Topic |
| --- | --- |
| [managym/README.md](managym/README.md) · [managym/__init__.pyi](managym/__init__.pyi) | Standalone engine install, recording/statistics, local Academy, typed stub |
| [manabot/README.md](manabot/README.md) | Published 15-module library API, Torch training/inference, MLX Metal eval, search, beliefs |
| [manabot/RESEARCH.md](manabot/RESEARCH.md) · [experiments/ledger.tsv](experiments/ledger.tsv) | Research agenda, verified findings, full experiment ledger |
| [docs/engine.md](docs/engine.md) · [docs/engine-python.md](docs/engine-python.md) | Rust rules engine internals and Python / `VectorEnv` / CSR API |
| [docs/deck-building.md](docs/deck-building.md) | Decklists, booster collation, Limited and Constructed format legality |
| [docs/observation-and-model.md](docs/observation-and-model.md) | v11 CSR policy inputs, card-program GRU, live-token attention, FiLM |
| [docs/learning.md](docs/learning.md) · [docs/training-loop.md](docs/training-loop.md) · [docs/training.md](docs/training.md) | Damped policy learning, collection closures, training and checkpoints |
| [docs/evaluation.md](docs/evaluation.md) · [docs/experiments.md](docs/experiments.md) | Crossed paired deals, Bradley-Terry Elo, replay checks, Etude trials |
| [docs/academy.md](docs/academy.md) · [protocol/experience-protocol-v1.md](protocol/experience-protocol-v1.md) | Local browser UI, custom Python bots, wire protocol |
| [docs/development.md](docs/development.md) · [TESTING.md](TESTING.md) · [AGENTS.md](AGENTS.md) | Validation by change area, host safety, contributor rules |

## Development

From a checkout (requires `uv` and a Rust toolchain); read [TESTING.md](TESTING.md) before running checks:

```bash
uv sync --locked --python 3.13 --extra dev
uv run --extra play maturin develop --release --manifest-path managym/Cargo.toml --features python

cd managym && cargo fmt --all -- --check && cargo clippy --all-targets --all-features -- -D warnings && cargo test && cd ..
uv run --extra dev pytest tests/
uv run python scripts/public_api.py check
uv run etude train manabot/recipes/local.py
```

## Licence

Manabot is licensed under the [MIT licence](LICENSE).

Manabot is an independent research project and unofficial Fan Content permitted under the Wizards of the Coast [Fan Content Policy](https://company.wizards.com/en/legal/fancontentpolicy). Not approved or endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.
