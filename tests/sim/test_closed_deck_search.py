"""Closed search uses viewer evidence and leaves the live game intact."""

from collections.abc import Callable
from dataclasses import replace
import json
import math

import pytest

from manabot.belief.deck_belief import (
    DeckBatch,
    DeckBelief,
    DeckEvidence,
    UniformDeckBelief,
    deck_counts,
    deck_evidence,
)
from manabot.belief.deck_mixture import MixtureDeckBelief, fit_archetype_mixture
from manabot.belief.state import ViewerHistory
from manabot.sim.search.deck_worlds import (
    EmptyDeckSupport,
    closed_flat_mc_scores,
    hypothesized_worlds,
)
from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.decision import Observation
from managym.disclosure import DecklistDisclosure


def _history(engine: managym.Env, viewer: int) -> ViewerHistory:
    return ViewerHistory.from_observation(
        Observation.from_json(engine.semantic_observation_json(viewer))
    )


def _tla_root(decklists: DecklistDisclosure = "closed") -> managym.Env:
    env = managym.Env(seed=42)
    env.reset(
        managym.GameSetup(
            [
                managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
                for key in ("ur_lessons", "gw_allies")
            ],
            decklists=decklists,
        )
    )
    return env


def _play_land_or_pass(
    env: managym.Env, obs: managym.Observation
) -> managym.Observation:
    advance = next(
        i
        for i, offer in enumerate(obs.action_space.actions)
        if offer.action_type
        in (
            managym.ActionEnum.PRIORITY_PLAY_LAND,
            managym.ActionEnum.PRIORITY_PASS_PRIORITY,
        )
    )
    return env.step(advance)[0]


def _land_root(
    main: dict[str, int], seed: int
) -> tuple[managym.Env, managym.Observation]:
    env = managym.Env(seed=seed)
    obs, _ = env.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig("viewer", {"Forest": 40}),
                managym.PlayerConfig("opponent", main),
            ],
            decklists="closed",
            mana_payment=("auto", "auto"),
        )
    )
    return env, keep_opening_hands(env, obs)


def _root_after_reveal(main: dict[str, int]) -> managym.Env:
    env, obs = _land_root(main, seed=1)
    for _ in range(4):
        if env.current_agent_index() == 0 and env.known_decklist(0).known_main:
            return env
        obs = _play_land_or_pass(env, obs)
    raise AssertionError("viewer never acted after seeing an opponent land")


@pytest.fixture(params=["uniform", "mixture"])
def deck_belief(request: pytest.FixtureRequest) -> DeckBelief:
    fmt = managym.format.Limited.of_boosters(["tla"])
    if request.param == "uniform":
        return UniformDeckBelief(fmt)
    mains = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key).deck.main
        for key in ("ur_lessons", "gw_allies")
    ]
    counts, keys = deck_counts(mains, fmt)
    mixture = fit_archetype_mixture(counts, keys, components=2, alpha=0.0001)
    return MixtureDeckBelief(mixture, fmt)


def test_closed_tla_search_repeats_without_mutating_root(
    deck_belief: DeckBelief,
) -> None:
    engine = _tla_root()
    viewer = engine.current_agent_index()
    assert viewer is not None
    history = _history(engine, viewer)
    root_digest = engine.state_digest()
    args = dict(decks=4, rollouts=2, seed=7, max_steps=35)

    result = closed_flat_mc_scores(engine, deck_belief, history, **args)
    repeated = closed_flat_mc_scores(engine, deck_belief, history, **args)
    assert repeated.batch == result.batch
    assert repeated.scores == result.scores
    assert engine.state_digest() == root_digest
    assert len(result.scores) == engine.action_count()
    assert all(math.isfinite(score) and 0 <= score <= 1 for score in result.scores)
    assert result.infeasible == result.exhausted == 0
    assert result.ess == 4
    assert result.simulations == engine.action_count() * 4 * 2


def test_learned_proposals_open_closed_search_worlds() -> None:
    from manabot.backends.torch.deck_hypothesis import OpponentDeckHypothesizer
    from manabot.belief.deck_hypothesis import LearnedDeckBelief

    fmt = managym.format.Limited.of_boosters(["tla"])
    model = OpponentDeckHypothesizer(
        fmt, sem_dim=8, card_dim=16, hidden_dim=32, context_dim=16
    ).eval()
    belief = LearnedDeckBelief(model, fmt)
    engine = _tla_root()
    viewer = engine.current_agent_index()
    assert viewer is not None
    digest = engine.state_digest()
    result = closed_flat_mc_scores(
        engine,
        belief,
        _history(engine, viewer),
        decks=3,
        rollouts=1,
        seed=7,
        max_steps=15,
    )
    assert engine.state_digest() == digest
    assert result.infeasible == result.exhausted == 0
    assert result.simulations == len(result.scores) * 3

    engine = _root_with_hidden_foretell()
    evidence = deck_evidence(engine, _history(engine, 0), fmt)
    assert evidence.hidden_slots[0].candidates == ("Sozin's Comet",)
    batch = belief.sample(evidence, count=3, seed=7)
    worlds = hypothesized_worlds(engine, batch, fmt, seed=7)
    assert len(worlds.worlds) == 3
    assert worlds.infeasible == worlds.exhausted == 0


def test_different_true_decks_produce_same_evidence_and_search_after_a_reveal(
    deck_belief: DeckBelief,
) -> None:
    first = _root_after_reveal({"Mountain": 40})
    second = _root_after_reveal({"Mountain": 24, "Swamp": 16})
    assert first.state_digest() != second.state_digest()
    assert first.semantic_observation_json(0) == second.semantic_observation_json(0)

    left = closed_flat_mc_scores(
        first,
        deck_belief,
        _history(first, 0),
        decks=4,
        rollouts=2,
        seed=89,
        max_steps=60,
    )
    right = closed_flat_mc_scores(
        second,
        deck_belief,
        _history(second, 0),
        decks=4,
        rollouts=2,
        seed=89,
        max_steps=60,
    )
    assert left.batch.evidence.known_main == {"Mountain": 1}
    assert left.batch.evidence.digest == right.batch.evidence.digest
    assert left.batch == right.batch
    assert left.scores == right.scores


def test_deck_world_keeps_closed_observation_and_enables_hand_constraints() -> None:
    engine = _root_after_reveal({"Mountain": 40})
    belief = UniformDeckBelief(managym.format.Limited.of_boosters(["tla"]))
    evidence = deck_evidence(engine, _history(engine, 0), belief.format)
    batch = belief.sample(evidence, count=1, seed=1)
    [world] = hypothesized_worlds(engine, batch, belief.format, seed=1).worlds

    constraints = json.loads(world.engine.hidden_hand_constraints_json(0))
    assert constraints["hand_size"] > 0
    expected_pool = world.sample.deck.main
    expected_pool["Mountain"] -= 1
    assert constraints["pool"] == {name: n for name, n in expected_pool.items() if n}
    assert world.engine.observation_for_player(0).opponent.main_counts is None
    assert (
        world.engine.semantic_decision_frame_json()
        == engine.semantic_decision_frame_json()
    )
    with pytest.raises(managym.AgentError, match="decklist closed"):
        world.engine.hidden_hand_constraints_json(1)


def test_deck_worlds_retry_only_exhausted_deals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _tla_root()
    viewer = engine.current_agent_index()
    assert viewer is not None
    belief = UniformDeckBelief(managym.format.Limited.of_boosters(["tla"]))
    evidence = deck_evidence(engine, _history(engine, viewer), belief.format)
    batch = belief.sample(evidence, count=3, seed=12)
    original = managym.Env.hypothesize_decklist
    seeds: list[int] = []

    def deal(
        env: managym.Env, known: managym.KnownDecklist, deck: managym.Deck, seed: int
    ) -> managym.Env:
        seeds.append(seed)
        if len(seeds) == 2:
            return original(env, known, deck, seed)
        if len(seeds) == 7:
            raise managym.InfeasibleHypothesis("no compatible hidden slot")
        raise managym.SamplingExhausted("no seeded deal")

    monkeypatch.setattr(managym.Env, "hypothesize_decklist", deal)
    result = hypothesized_worlds(engine, batch, belief.format, seed=12)
    assert len(seeds) == len(set(seeds)) == 7
    assert result.infeasible == result.exhausted == 1
    [world] = result.worlds
    assert world.sample == batch.samples[0]
    assert world.deal_seed == seeds[1]


def test_deck_worlds_reject_tampered_batch_before_dealing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _root_after_reveal({"Mountain": 40})
    belief = UniformDeckBelief(managym.format.Limited.of_boosters(["tla"]))
    evidence = deck_evidence(engine, _history(engine, 0), belief.format)
    batch = belief.sample(evidence, count=2, seed=1)
    first, last = batch.samples

    def deal(
        env: managym.Env, known: managym.KnownDecklist, deck: managym.Deck, seed: int
    ) -> managym.Env:
        pytest.fail("a tampered batch reached the engine")

    monkeypatch.setattr(managym.Env, "hypothesize_decklist", deal)
    for invalid in (replace(last, weight=-1), replace(last, weight=math.nan)):
        with pytest.raises(ValueError, match="violates public constraints"):
            hypothesized_worlds(
                engine, replace(batch, samples=(first, invalid)), belief.format, seed=1
            )

    assert evidence.known_main == {"Mountain": 1}
    edited = replace(batch, evidence=replace(evidence, known_main={}))
    with pytest.raises(ValueError, match="does not match its bound closed decklist"):
        hypothesized_worlds(engine, edited, belief.format, seed=1)


def test_flat_mc_pools_weights_from_worlds_that_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _tla_root()
    viewer = engine.current_agent_index()
    assert viewer is not None

    class WeightedBelief(UniformDeckBelief):
        def sample(
            self,
            evidence: DeckEvidence,
            *,
            count: int,
            seed: int,
            check: Callable[[], None] | None = None,
        ) -> DeckBatch:
            batch = super().sample(evidence, count=count, seed=seed, check=check)
            return replace(
                batch,
                samples=tuple(
                    replace(sample, weight=weight)
                    for sample, weight in zip(
                        batch.samples, (3.0, 1.0, 10.0), strict=True
                    )
                ),
            )

    outcomes = iter((1.0, 0.0, None))

    def rollout(
        branch: managym.Env, worlds: int, rollouts: int, seed: int, max_steps: int
    ) -> tuple[list[float], int, int]:
        score = next(outcomes)
        if score is None:
            raise managym.SamplingExhausted("no deal for rollout")
        actions = branch.action_count()
        assert worlds == 1
        return [score] * actions, actions * rollouts, 0

    monkeypatch.setattr(managym.Env, "flat_mc_scores", rollout)
    result = closed_flat_mc_scores(
        engine,
        WeightedBelief(managym.format.Limited.of_boosters(["tla"])),
        _history(engine, viewer),
        decks=3,
        rollouts=2,
        seed=19,
    )
    assert result.scores == (0.75,) * engine.action_count()
    assert result.ess == pytest.approx(1.6)
    assert (result.infeasible, result.exhausted) == (0, 1)
    assert result.simulations == 4 * engine.action_count()


def test_open_stale_and_nonacting_evidence_refused() -> None:
    engine = _tla_root()
    belief = UniformDeckBelief(managym.format.Limited.of_boosters(["tla"]))
    viewer = engine.current_agent_index()
    assert viewer is not None
    history = _history(engine, viewer)
    evidence = deck_evidence(engine, history, belief.format)
    batch = belief.sample(evidence, count=1, seed=2)

    other = _history(engine, 1 - viewer)
    with pytest.raises(ValueError, match="viewer.s active decision"):
        closed_flat_mc_scores(engine, belief, other, decks=1, rollouts=1, seed=2)
    with pytest.raises(ValueError, match="viewer-bound"):
        hypothesized_worlds(
            engine,
            replace(batch, evidence=replace(evidence, known=None)),
            belief.format,
            seed=2,
        )

    engine.step(0)
    with pytest.raises(ValueError, match="history does not match"):
        deck_evidence(engine, history, belief.format)
    with pytest.raises(managym.AgentError, match="stale or inconsistent"):
        hypothesized_worlds(engine, batch, belief.format, seed=2)

    opened = _tla_root("open")
    with pytest.raises(ValueError, match="open decklists"):
        deck_evidence(opened, _history(opened, viewer), belief.format)


def _root_with_hidden_foretell() -> managym.Env:
    engine, obs = _land_root({"Mountain": 30, "Sozin's Comet": 10}, seed=7)
    for _ in range(30):
        foretell = next(
            (
                i
                for i, offer in enumerate(obs.action_space.actions)
                if offer.description == "Foretell Sozin's Comet"
            ),
            None,
        )
        if foretell is not None:
            engine.step(foretell)
            break
        obs = _play_land_or_pass(engine, obs)
    else:
        pytest.fail("opponent never foretold a card")
    return engine


def test_hidden_foretell_binds_deck_support(deck_belief: DeckBelief) -> None:
    engine = _root_with_hidden_foretell()
    [slot_class] = engine.hidden_slot_classes(0)
    assert slot_class.kind == "foretold"
    assert slot_class.count == 1
    assert "Sozin's Comet" in slot_class.candidates
    assert managym.HiddenSlotClass.from_dict(slot_class.to_dict()) == slot_class

    evidence = deck_evidence(engine, _history(engine, 0), deck_belief.format)
    [slot] = evidence.hidden_slots
    assert (slot.kind, slot.candidates, slot.count) == (
        "foretold",
        ("Sozin's Comet",),
        1,
    )
    assert "Sozin's Comet" not in evidence.known_main

    # This seed makes the hidden-slot-free proposals miss Comet in both priors.
    sample_seed = 1
    batch = deck_belief.sample(evidence, count=4, seed=sample_seed)
    result = hypothesized_worlds(engine, batch, deck_belief.format, seed=0)
    assert len(result.worlds) == 4
    assert result.infeasible == result.exhausted == 0

    without = replace(evidence, hidden_slots=())
    unconditioned = deck_belief.sample(without, count=4, seed=sample_seed)
    assert all(
        "Sozin's Comet" not in sample.deck.main for sample in unconditioned.samples
    )
    with pytest.raises(EmptyDeckSupport) as rejected:
        hypothesized_worlds(engine, unconditioned, deck_belief.format, seed=0)
    assert (rejected.value.infeasible, rejected.value.exhausted) == (4, 0)
