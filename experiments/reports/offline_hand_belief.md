# Offline opponent hand prediction on closed TLA games

Does the public record between a viewer's decisions help predict the opponent's
hand beyond the viewer's own observations in closed `w160l8` self-play? I
predict that adding the log to own-decision keyframes lowers held-out exact
multiset NLL by at least **0.010 nats per unknown card** overall and beats
shuffled history. A paired 95% game-bootstrap interval for log minus keyframes
entirely above −0.010 nats per card refutes the predicted magnitude. An interval spanning
zero against the shuffled control leaves evidence for game-specific history
inconclusive. The rental cap is **USD 10**, including startup.

The current keyframe, own-decision keyframes, and keyframes with public group
headers, roles, and priority passes use the same history trunk and head. The
physical deal and the existing single-frame predictor are reference rows. The
first scored comparison uses the pinned `w160l8@40902` u2000 checkpoint for
greedy play on both seats, 600 training games, 128 held-out games, and 2,000
optimizer steps per arm. Pools are disjoint across splits. The true starting
opponent deck is given to every scorer as a candidate, with the same public
availability and known-card constraints. This isolates hand prediction given
a deck and leaves deck inference and playing strength open.

## Scoring slices

- `open_mana_response` requires at least two currently untapped opposing lands
  and a public opposing pass on the viewer's current or previous turn with at
  least two untapped lands and a nonempty opposing hand.
- `suspicious_combat` requires an opponent attack on the current or previous
  turn into a larger untapped creature, with at least one untapped opposing
  land and a nonempty opposing hand at the observed board cut. Larger means
  the prospective blocker's power reaches the attacker's toughness and its
  toughness exceeds the attacker's power. The test accounts for flying, reach
  and the attacker's cannot-be-blocked flag. Blocker eligibility is a board
  proxy for the full blocking rules.
- `missed_land_or_screw` requires two or more unknown cards on opponent turns
  3–6, and either fewer opposing lands than opponent turns or zero land plays
  on the last completed opposing turn observed by the reader.
- `explaining_away` requires turn 5 or later, at least two unknown opposing
  cards and an open-mana pass as defined above at least two turns earlier.

Each history control keeps the root's keyframe, deck and copy counts. Donor
history comes from another held-out game, matching turn, opposing lands and
unknown hand size where available. Matching relaxes hand size, then lands,
then turn. Current hand emptiness is known at acting roots. Public board cuts
expose a hand count, so historical pass and attack tags use nonempty hand
rather than inferring what portion was unknown to a seat. Lands are a proxy
for available mana, and land shortfall can reflect removal. Late turns can
dominate a card-weighted score. Broad slices may overlap, and intervals
resample games within each slice without a multiple-comparison correction.

## Scored run status

2026-12-02. The L4 gate was requested at `3dabd3f66e760d7f6646e77cb5b4953420e99818`
under the USD 10 experiment limit. RunPod returned HTTP 429 for its daily
rate limit. Etude quoted a Colab L4 under the same USD 8 job limit. Colab
refused allocation for launch `d8eb6461ea94` because of active sessions or
capacity. Etude recorded no admitted run and USD 0.00 committed. The scored
`w160l8` result and the board comparison await L4 capacity.

2026-12-03. Relaunched the same job at `f1a3023a3a1c7219aba73d32cbe5991a7e96d0d7`
on a Vast RTX 5090 (on-demand `mtg213-vast5090-097`, USD 0.92/hour, quoted
USD 3.90) because no L4 was available. Lium could not be quoted: Etude
rejected its availability reply. The question, data and settings are
unchanged.
