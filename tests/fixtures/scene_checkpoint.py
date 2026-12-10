"""A tiny saved Scene policy for the search evaluators."""

from collections.abc import Sequence
from pathlib import Path

from manabot.backends.torch.checkpoint import BACKEND
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.decision_settings import DecisionSettings
from manabot.scene.rows import SceneSpace
import managym


def save_scene_checkpoint(
    path: Path,
    settings: DecisionSettings,
    *,
    player_configs: Sequence[managym.PlayerConfig] | None = None,
) -> None:
    """Bind to `player_configs` when given, otherwise to the world decks."""
    space = SceneSpace(settings)
    BACKEND.save_policy(
        ScenePolicy(16, 2, depth=1, space=space),
        space,
        path,
        player_configs=player_configs,
    )
