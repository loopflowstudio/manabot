# Double tau for TLA trophies, keep the KL floor optional

Doubling policy damping (tau) gave the `w64` trophy recipe more selective
combat without giving up strength. A small forward-KL floor kept combat
choices open for longer, but the arm with the floor lost to doubled tau
alone at update 1,000. Tau ×2 became the default for fresh trophy runs,
with the floor available when keeping rare actions playable matters more.

## Combat opened before the scores separated

The original policy learned to declare almost every offered attacker and
blocker. Once a two-option choice gets that lopsided, reverse KL has little
pull on the rare action. Forward KL still penalizes making an action rare
if the reference policy puts weight on it. The experiment compared that
floor with more damping, using fresh policies and a warm start from an
already locked checkpoint.

| Arm | Seeds | Heuristic score at 400 | vs control at 400 | Attackers / blockers declared | Probe attacks saturated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control, tau 0.05 | 3 | 64% | — | 97% / 86% | 36–65% |
| Forward KL 0.002 | 3 | 71% | 51% | 84% / 69% | 0% |
| Forward KL 0.01 | 3 | 70% | 46% | 81% / 68% | 0% |
| Tau ×2 | 2 | 73% | 50% | 78% / 75% | 9–25% |
| Tau ×4 | 2 | 72% | 52% | 77% / 71% | 1–2% |
| Tau ×2 + forward KL 0.002 | 2 | 74% | 53% | 85% / 71% | 0% |

The heuristic and declaration rates use 32 crossed deals (128 games per
seed). Head-to-head play paired every treated seed with every control seed.
Probe saturation means the declare-vs-decline gap exceeded 9.2 log-odds.
Tau ×2 reduced saturation rather than eliminating it. The larger floor
(0.01) eliminated it but scored just 43% against the control at update 200
and 46% at 400, despite a better heuristic score.

In a one-seed warm start, forward KL 0.01 took attack and block gaps of
11.3 and 21.2 down to 2.2 and 0.9 within 25 updates. By update 100, neither
probe was saturated. Without the floor, 16% of attacks and 61% of blocks
were still saturated at that point. There was no held-out evaluation of
these warm starts, so this shows recovery of choice, not recovery of skill.

## Longer training changed the tradeoff

One seed of each tau arm continued to update 1,000. On the original held-out
series, each scored 56–62% against its own checkpoint from half as many
updates. But the tau-only policies began locking again. The final probe
measured 35% saturated attacks and 17% saturated blocks for tau ×2,
27% and 12% for tau ×4, and 0% and 3% for tau ×2 with the floor.

Tau ×2 still responded to the board. Around update 1,000, an untapped
opposing 9/9 shifted its attack gap by −7.0, and a friendly 9/9 by +8.0.
With the floor those shifts were −3.5 and +2.7. Saturation gives up some
exploration, but confident attacks can still respond to the position.

| Final round at update 1,000 | Score of first | Games | 95% interval |
| --- | ---: | ---: | ---: |
| Tau ×2 + floor vs tau ×2 | 46.6% | 3,584 | 45.0–48.2% |
| Tau ×2 + floor vs tau ×4 | 48.8% | 3,896 | 47.2–50.4% |
| Tau ×4 vs tau ×2 | 50.2% | 4,168 | 48.7–51.7% |
| Tau ×2 + floor vs heuristic | 75.0% | 3,260 | 73.5–76.5% |
| Tau ×2 vs heuristic | 78.2% | 1,616 | 76.2–80.2% |
| Tau ×4 vs heuristic | 76.9% | 3,748 | 75.5–78.2% |

The final round drew from all 873 held-out pools. The intervals treat games
as independent, so games sharing decks make them somewhat too narrow.
More importantly, the round still compares one training seed per arm.

## A glimpse of what the bot values

In 41,372 self-play player-games, card games-in-hand win rates correlated
0.38 with the 17Lands human rates across the 166 cards with at least 1,000
bot games in hand. Relative to each side's average, the bot rated Wartime
Protestors, Diligent Zookeeper and The Boulder, Ready to Rumble higher.
It rated Cunning Maneuver, Sun-Blessed Peak, Secret Tunnel and Airbender's
Reversal lower. These are fixed trophy decks, so a card's rate also picks
up the strength of the decks it appears in.

## When to bring back the floor

Use `tau_scale=0.1` with no floor for this `w64` recipe. Tau ×4 showed no
clear advantage. Revisit `reference_forward_kl=0.002` if saturation starts
to hurt held-out play at longer horizons, or if a use case explicitly
needs the policy to keep rare legal choices available. Replicate the
longer comparison across seeds before trading away strength for openness.

Training was $33.52 by the launcher estimate, with evaluation on owned
machines. [Original trophy baseline](tla_trophies.md#held-out-evaluation-through-update-400) ·
[Final round](../data/mtg408/report/final-round.png) ·
[Per-card table](../data/mtg408/cards.html)
