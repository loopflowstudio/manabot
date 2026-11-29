"""Compare TLA opponent-deck priors on frozen reveals and a closed decision."""

import argparse
from collections import Counter
from functools import partial
import json

import numpy as np

from experiments.tla_trophies import POOLS, corpus_path
from manabot.belief.deck_belief import FormatDeckBelief, deck_counts
from manabot.belief.deck_data import corpus_decks, reveal, reveal_at
from manabot.belief.deck_fit import (
    ExchangeableDeckBelief,
    exchangeable_deck_log_probability,
    score_deck_arm,
)
from manabot.belief.deck_mixture import MixtureDeckBelief, fit_archetype_mixture
from manabot.belief.state import ViewerHistory
from manabot.pools import PoolCorpus
from manabot.sim.search.deck_worlds import closed_flat_mc_scores
from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.academy.card_faces import colors
from managym.decision import Observation, PublicCommitment

REVEAL_COUNTS = (0, 4, 8, 12, 16, 20, 28)


def baselines(corpus: PoolCorpus) -> None:
    fmt = managym.format.Limited.of_boosters(["tla"])
    train = corpus_decks(corpus, "train")
    counts, keys = deck_counts([example.main for example in train], fmt)
    arms: dict[str, ExchangeableDeckBelief] = {"Uniform": FormatDeckBelief(fmt)}
    for components in (1, 64):
        mixture = fit_archetype_mixture(counts, keys, components=components)
        arms[f"EM ({components})"] = MixtureDeckBelief(mixture, fmt)

    rng = np.random.default_rng(0)
    shuffles = [
        reveal(example.main, rng) for example in corpus_decks(corpus, "held_out")
    ]
    print(f"Held-out nats per draw ({len(train):,} train, {len(shuffles):,} held out)")
    print(f"{'Known':>5}" + "".join(f"{name:>12}" for name in arms), flush=True)
    for known in REVEAL_COUNTS:
        # Every arm and reveal count sees prefixes of the same physical deals.
        reveals = [reveal_at(cards, known) for cards in shuffles]
        losses: list[str] = []
        for belief in arms.values():
            metrics = score_deck_arm(
                belief,
                reveals,
                log_probability=partial(exchangeable_deck_log_probability, belief),
                samples=4,
            )
            assert metrics.nats_per_draw is not None
            losses.append(f"{metrics.nats_per_draw:12.3f}")
        print(f"{known:5}" + "".join(losses), flush=True)

    show_closed_root(arms)


def show_closed_root(arms: dict[str, ExchangeableDeckBelief]) -> None:
    game = managym.Env(seed=42)
    players = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
        for key in ("ur_lessons", "gw_allies")
    ]
    obs, _ = game.reset(
        managym.GameSetup(players, decklists="closed", mana_payment=("auto", "auto"))
    )
    obs = keep_opening_hands(game, obs)
    # Play a land on each turn to reach cast/pass priority with a revealed Plains.
    for _ in range(3):
        play_land = next(
            index
            for index, offer in enumerate(obs.action_space.actions)
            if offer.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
        )
        obs = game.step(play_land)[0]

    viewer = obs.agent.player_index
    observation = Observation.from_json(game.semantic_observation_json(viewer))
    history = ViewerHistory.from_observation(observation)
    assert observation.decision is not None
    commitments = [
        PublicCommitment.from_payload(offer["public_commitment"])
        for offer in observation.decision.offers
    ]
    known = ", ".join(
        f"{count} {name}"
        for name, count in sorted(game.known_decklist(viewer).known_main.items())
    )
    print(f"\nClosed TLA root, turn {obs.turn.turn_number}, seat {viewer}")
    print(f"Known opponent main-deck cards: {known or 'none'}")

    definitions = {
        card["name"]: card
        for card in json.loads(managym.card_definitions_json())
        if not card["is_token"]
    }
    for arm, belief in arms.items():
        result = closed_flat_mc_scores(
            game, belief, history, decks=3, rollouts=4, seed=7
        )
        print(
            f"\n{arm} | ESS {result.ess:.2f} | {result.infeasible} infeasible | "
            f"{result.exhausted} exhausted | {result.simulations} rollouts, "
            f"{result.cap_hits} capped"
        )
        for index, sample in enumerate(result.batch.samples, start=1):
            lands = 0
            by_color: Counter[str] = Counter()
            for name, count in sample.deck.main.items():
                definition = definitions[name]
                if "Land" in definition["types"]["types"]:
                    lands += count
                else:
                    for color in colors(definition):
                        by_color[color] += count
            color_counts = " ".join(f"{color} {by_color[color]}" for color in "WUBRG")
            print(
                f"  Deck {index}: {lands} lands | nonland copies by color {color_counts}"
            )
        for commitment, score in zip(commitments, result.scores, strict=True):
            verb = commitment.kind.replace("_", " ").capitalize()
            action = f"{verb} {commitment.card}" if commitment.card else verb
            print(f"  {action}: {score:.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "baselines", help="score the three deck priors and show a closed root"
    )
    parser.parse_args(argv)
    path = corpus_path()
    if not path.is_file():
        parser.error(
            f"the trophy corpus {path} is missing. Fetch it with "
            f"`uv run --extra artifacts python -m manabot.data fetch {POOLS}`."
        )
    baselines(PoolCorpus.read(path))


if __name__ == "__main__":
    main()
