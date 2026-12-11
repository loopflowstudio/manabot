"""A two-stage self-play run: elves for two updates, then elves and ogres."""

from manabot.infra.run_settings import RunSettings
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene.config import SceneConfig
from manabot.training.deck_schedule import DeckSchedule, DeckStage
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.self_play import SelfPlay
from managym import WORLD_SETUP, Deck

DECKS = UniformDecks(
    decks=(
        Deck({"Mountain": 8, "Gray Ogre": 8}),
        Deck({"Forest": 8, "Llanowar Elves": 8}),
    ),
    sampling="uniform-independent-v1",
    group_sizes=(1, 1),
    decklists="closed",
    entry_ids=("ogres", "elves"),
)
SCHEDULE = DeckSchedule(
    groups=("ogres", "elves"),
    stages=(
        DeckStage(name="elves", weights=(0, 1), updates=2, blend_updates=0),
        DeckStage(name="both", weights=(1, 1), updates=None, blend_updates=0),
    ),
)


def self_play_settings(architecture: str, **run_settings: int) -> SelfPlay:
    base = gray_ogre_self_play(horizon=4)
    values = base.model_dump() | {
        "match": None,
        "deck_source": DECKS,
        "deck_schedule": SCHEDULE,
        "learning": DampedPolicyLearning(gradient="damped_policy", min_advantage=0),
        "transitions": 4,
        "batch_closure": "exact-quota",
        "run_settings": RunSettings(combat_probe_every=0, **run_settings),
    }
    if architecture == "scene":
        # Scene collection takes whole games only.
        values |= {
            "scene": SceneConfig(16, 2, depth=1),
            "model": None,
            "batch_closure": "complete-games",
        }
    else:
        values["model"] = base.model.model_copy(update={"world": WORLD_SETUP})
    return SelfPlay.model_validate(values)
