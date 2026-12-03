# Instant creature removal timing on TLA trophy decks

Does holding instant creature removal improve the native heuristic against
sampled `w160l8`? Over 160 held-out TLA deals crossed over decks and seats, I
predict that hold (A) gains at least 1 percentage point over the immediate
baseline and hold with exceptions (B) gains at least 3 points, including at
least 2 points over A. An upper paired 95% bound below a predicted gain refutes
that prediction. For shipment, reject an arm if its upper bound against the
baseline is below zero. Keep the baseline if both arms are rejected and
choose the surviving arm if one is rejected. When both beat the baseline by
point estimate, prefer B unless A's lower 95% bound against B is above zero.
When only one beats the baseline by point estimate, choose it. Otherwise
choose the higher paired point estimate, with B breaking a tie.
Every game must pass replay and match the checkpoint sampling seed across
arms. The comparison runs locally with a USD 0 rental cap.

Both hold policies lost 2.50 percentage points to the immediate arm. The
frozen rule keeps `native-v4`.

## Design

All three arms shared two valuation fixes for recognizing attack triggers
and choosing which blocker to remove. The fixes were removed with the
timing arms. `main` keeps the original `native-v4` valuation.

- **Immediate.** Use the existing `native-v4` timing.
- **Hold (A).** Cast at a declared opposing attacker or at a worthy target
  on the opponent's end step. Immediate lethal keeps its existing priority.
- **Hold with exceptions (B).** Also cast before an active opposing attack
  trigger, against a worthy target when the stack is empty and the opponent
  has shown blue and has zero open mana, or to clear a blocker for a
  profitable attack at the start of own combat.

The opponent is the sampled float32 checkpoint
`tla_trophies_colab_500k_v2/w160l8@40902` at update 2000 on MLX
(SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`).
The TLA trophy pool corpus is
`fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`.
All arms use closed decklists, the first 64 heuristic offers, and the same
checkpoint seed at every deal and leg. A draw scores half a win. The
bootstrap resamples whole four-game deals, using the same resamples for all
three contrasts.

## Held-out results

The paired intervals refute all three predicted gains.

| Heuristic arm | Wins | Losses | Draws | Score (95% deal interval) |
| --- | ---: | ---: | ---: | ---: |
| Immediate | 216 | 424 | 0 | 33.75% (30.63–36.88%) |
| Hold (A) | 200 | 440 | 0 | 31.25% (28.28–34.22%) |
| Hold with exceptions (B) | 200 | 440 | 0 | 31.25% (28.13–34.53%) |

| Paired contrast | Score delta (percentage points) | 95% deal interval |
| --- | ---: | ---: |
| A − immediate | −2.50 | −4.84 to −0.31 |
| B − immediate | −2.50 | −4.53 to −0.47 |
| B − A | 0.00 | −1.88 to +1.88 |

All 1,920 games passed replay across 203,204 decisions. The 640 checkpoint
seeds matched by deal and leg across all arms. The coordinate SHA-256 was
`9de730b3a89cfd5876cb13bc529ef5298fb53b1da0153ee59b31b677e821abff`.

Archived `native-v4` won 217 of 640 games on the same split against the
same checkpoint. Immediate won 216 of 640 here. Deal pairing between
the two runs remains unverified. [Native heuristic v4 report](native_heuristic_v4.md#against-w160l8)

### Removal timing

Each cell counts **casts / mana misses / copies held at game end**. The
census includes forced passes at empty-stack priority.

- A **cast** counts when the chooser casts an instant whose estimated best
  play removes an opposing creature.
- A **mana miss** counts once per copy, turn and step when timing permits a
  cast and mana is short. When the engine offers no cast, the census uses
  visible mana and the printed cost to estimate affordability.
- A **copy held at game end** must still be in hand. Count it under the
  last window where it had a worthy target and enough mana but timing
  prevented the cast.

| Priority window | Immediate | Hold | Hold with exceptions |
| --- | ---: | ---: | ---: |
| Own other priority | 0 / 0 / 10 | 0 / 0 / 0 | 208 / 359 / 0 |
| Own main | 479 / 1,299 / 0 | 0 / 0 / 110 | 36 / 388 / 35 |
| Own beginning of combat | 62 / 586 / 0 | 0 / 0 / 4 | 144 / 294 / 0 |
| Own combat | 15 / 1,172 / 0 | 0 / 0 / 47 | 8 / 665 / 7 |
| Own end | 1 / 606 / 0 | 0 / 0 / 14 | 0 / 179 / 3 |
| Opponent other priority | 0 / 0 / 0 | 0 / 0 / 5 | 0 / 16 / 0 |
| Opponent main | 0 / 0 / 1 | 0 / 0 / 1 | 25 / 639 / 0 |
| Opponent beginning of combat | 38 / 876 / 0 | 0 / 0 / 8 | 21 / 449 / 1 |
| Opponent combat | 42 / 1,996 / 1 | 267 / 1,866 / 1 | 91 / 2,273 / 2 |
| Opponent end | 1 / 841 / 0 | 132 / 1,476 / 0 | 45 / 964 / 0 |
| **Total** | **638 / 7,376 / 12** | **399 / 3,342 / 190** | **578 / 6,226 / 48** |

Hold made all 399 casts during opposing combat or the opponent's end step.
The exceptions raised the count to 578 and reduced copies held at game end
from 190 to 48. Both arms won 200 games.

### Replay examples

- Deal `40913`, leg `2`. Immediate used Firebending Lesson on Treetop
  Freedom Fighters at the start of the opponent's turn-5 combat (choice
  `12`). Hold and hold with exceptions let it attack before using the same
  spell on it (choice `14`). Immediate won, and both hold arms lost.
- Deal `40909`, leg `2`. Immediate spent its first Lost Days on Ty Lee, Chi
  Blocker in its turn-10 main phase (choice `37`). Hold used that copy on
  Water Tribe Captain at the opponent's turn-17 end step (choice `187`)
  and cast another at the turn-19 end step. Hold won, and immediate and
  hold with exceptions lost.
- Deal `40915`, leg `0`. Hold with exceptions used Sold Out on Sokka,
  Lateral Strategist at the start of turn-11 opposing combat (choice
  `50`). Hold used Sold Out on Sokka after the attack trigger resolved
  and gave the opponent a card (choice `56`). Hold won the leg, and hold
  with exceptions lost.

### Selector cost

On 2026-12-02, the held-out run used an optimized Python extension from the
frozen sources after a partial dev run showed slow throughput. Each arm
played 128 self-play games on the first 32 held-out deals on the M4 Max.

| Arm | Selector calls | Mean (µs) | p99 (µs) | Max wall (µs) | Max thread CPU (µs) | Self-play (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate | 34,366 | 4.34 | 36.42 | 144.00 | 144.25 | 0.75 |
| Hold | 41,166 | 4.86 | 53.15 | 137.92 | 138.17 | 0.92 |
| Hold with exceptions | 34,496 | 4.45 | 42.92 | 154.04 | 154.29 | 0.74 |

Every arm met the 50 µs mean, 1 ms maximum thread CPU, and 5 s self-play
budgets in this sample.

## Limits

Hold delayed casts without reserving mana. Across the games, it left 190
copies in hand at game end that had been castable during a closed window,
compared with 12 for immediate.

The shown-blue tapped-out exception could open any empty-stack priority
window on either turn (`EffectContext::window` in `impact.rs` at `fa10a1408`).
Through this exception, hold with exceptions made 208 of its 578 casts in
its own upkeep and draw steps.

The comparison covers instant creature removal against a single checkpoint,
against which the heuristic won about a third of its games. The results
rule out the two tested selectors. A selector that keeps mana available
for held removal would require its own comparison.

## Training smoke

The immediate arm changed 2 of 4,370 choices when replaying the 16 native-v4
self-play games recorded at `664509d7c`. In both seatings of deal `1492900`,
turn 12 changed an announced removal target from Fire Navy Trebuchet to Fire
Sages. Fire Sages could stop the 2-power attackers in a trade, so the new
blocker comparison removed the extra value of clearing Trebuchet.

All 48 games on the four training deals passed replay with zero invalid
games or divergences. The 16 checkpoint deal/leg seeds matched across all
three arms (coordinate SHA-256
`a9b59fee9bce0017f3942c9c412e034ef3bc3ba99e10843a547b04990902b3c9`).

| Arm | Own main casts | Opponent combat casts after attackers | Opponent end-step casts | All casts | Window open without mana | Held at game end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate | 17 | 0 | 0 | 22 | 529 | 3 |
| Hold | 0 | 3 | 15 | 18 | 152 | 8 |
| Hold with exceptions | 0 | 1 | 1 | 19 | 437 | 3 |

On deal `1492900`, leg 1, the immediate arm cast Firebending Lesson in its
turn-7 main phase. Hold waited for opposing combat on turn 8 and later cast
Lightning Strike at the opponent's turn-14 end step. The exceptions arm
cast Firebending Lesson at its turn-5 early priority. Hold won the leg and
the other two arms lost it. The three traces are indexed together in the
training summary.

In a separate repeat with the dev Python extension on the M4 Max, both hold
arms exceeded the 1 ms thread CPU budget. All three took over 5 s for
16 self-play games.

| Arm | Mean selector time (µs) | Max thread CPU (µs) | Self-play (s) |
| --- | ---: | ---: | ---: |
| Immediate | 13.65 | 677 | 10.11 |
| Hold | 27.33 | 1,255 | 36.36 |
| Hold with exceptions | 19.14 | 1,006 | 15.63 |

## Reproduction

The prediction and scoring sources were frozen at `fa10a1408`. The timing
command and its selector arms live at that revision. Check it out, build
the optimized native extension and fetch the two inputs.
The arena uses the corpus at its manifest path by default. For a separately
staged corpus, set `ETUDE_INPUTS_DIR` to the directory containing `pools.json`.

```bash
git fetch origin fa10a14087731f95c33461eb52d008405a8385ff
git switch --detach fa10a1408
uv sync --locked --python 3.13 --extra play --extra artifacts --extra reports \
  --extra evaluation --extra mlx --no-install-package managym
CARGO_BUILD_JOBS=2 uv run --no-sync maturin develop --release --locked \
  --manifest-path managym/Cargo.toml --features python
doppler run -p manabot -c prd -- \
  uv run --no-sync python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- \
  uv run --no-sync etude fetch 'tla_trophies_colab_500k_v2/w160l8@40902' \
  policies/00002000-raw.safetensors .runs/mtg672/policy

uv run --no-sync python -m experiments.instant_removal_timing \
  --split held_out --deals 160 --timing-deals 32 --device mlx \
  --checkpoint .runs/mtg672/policy/00002000-raw.safetensors \
  --output-dir .runs/mtg672/reproduce-held-out-160

uv run --no-sync python -m experiments.instant_removal_timing \
  --split train --deals 4 --timing-deals 4 --device mlx \
  --checkpoint .runs/mtg672/policy/00002000-raw.safetensors \
  --output-dir .runs/mtg672/reproduce-train-4
```

Local receipts live in `.runs/mtg672/held-out-160/` and `.runs/mtg672/train-4/`.
Each `summary.json` indexes the matched replay traces by deal and leg. The
arena retains `rows.json` and `replay.json` beside each trace.
