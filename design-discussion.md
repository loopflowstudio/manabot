# Design discussion, 2026-11-14

Jack Heart: "Let's go back and explore what the design of the belief model that we're training is and how it interconnects with what's going on in the deck builder. Maybe you should catch up on what's been done in that task"

Current conversation focus is understanding the sampler and MTG-349's latest
builder direction. This requests no experiment restart or launcher repair.
Read MTG-349's current checkout notes in `scratch/limited-next-phase.md`,
`scratch/deck-builder-training.md` and the later status sections of
`scratch/limited-deck-building.md`; those are background, not new authorization
to execute MTG-349 here.

## Clarified purpose

Jack Heart: "The belief model is meant for search during gameplay"

Jack Heart: "Right and this builds on work I did previously, where I saw that using search with uniform distributions over valid possible worlds was worse but actually not that much worse than oracle-guided search  the goal here would be to train a belief model. I guess there are two goals:
1. Train a belief model that we can use for the purpose it's discussed.
2. Continue to push the limits of multi-stage training or multi-model training and discover the difficulties and the requirements of that kind of setup."

The prior search comparison is a person-reported result; its exact run,
sampling measure and compute budget have not been recovered in this discussion.
Do not silently equate "uniform distributions over valid possible worlds"
with the sampler implementation's physical-deal prior.

The sampler serves gameplay search. Deck-builder rewards remain the separate
opening-value versus full-game-outcome comparison; substituting later search
value estimates is not selected. Two outcomes matter: a usable trained belief
model, and concrete learning about composing model-training stages. Launcher
and orchestration work should support an executed model pipeline rather than
become a replacement deliverable. No Graph restart is requested here.

## Training-game reuse

Jack Heart: "At least in theory you could be using the training games as input data themselves"

The multi-model system should permit belief training to consume games produced
during player training, rather than require a separate final-player collection
stage. This is an open design discussion: final-player games versus mixed
training-history games is not selected. The retained Ataraxos source review in
`experiments/ataraxos-transfer.md` reports final-policy self-play for belief
training; direct Nature retrieval in this discussion failed at its cookie redirect.
Earlier behavior changes the action-conditioned hidden-state distribution;
producer/checkpoint identity matters when selecting or weighting reused games.

## Current design after the Task conversation

Jack Heart, comment 13f06c68-0d20-41f2-95f5-fc44d514850c:
"New design from the Task conversation: reuse completed player-training games through immutable producer-selected snapshots; exercise the real data handoff before expanding orchestration. Read scratch/tla-belief-sampler.md and scratch/design-discussion.md. Preserve prior work and USD25 cap. Stop at interactive demo; no auto-land."

This later direction supersedes the open design status above. The active plan
supports explicit mixtures with equal-game weighting; original frozen-player
TLA remains the first scientific reference. The code/execution boundaries and
remaining real proofs are in `scratch/tla-belief-sampler.md`.
