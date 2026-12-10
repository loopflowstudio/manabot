"""Small W/D/L policy for Academy and benchmark searches on the TLA matchup."""

from pathlib import Path

import torch

from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
import managym


def write_search_checkpoint(path: Path, *, hidden_dim: int = 8) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(15)
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=hidden_dim,
            num_attention_heads=2,
            value_kind="categorical_wdl",
            world="ur-lessons-vs-gw-allies",
        ),
    )
    save_checkpoint(
        agent,
        space,
        path,
        player_configs=[
            managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
            for key in ("ur_lessons", "gw_allies")
        ],
    )
