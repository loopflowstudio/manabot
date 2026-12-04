"""Resolve TLA trophy pairings and play standing deals with replay checks.

Standing trials and throughput deals address the verified held-out corpus
order. Historical schedules can refer to positions in a filtered population.
Selected pools must be playable in the loaded catalog.
The worker and its playing helpers define the Etude evaluation environment.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
import subprocess

from etude.eval.records import Code, Environment, Match
from etude.eval.result import Emit, Result, Tables
from pydantic import Field

from manabot.eval.agent_loader import EvalTarget, checkpoint_uses_scene, select_device
from manabot.eval.agents import match_uses_scene, resident_policies
from manabot.eval.batch_play import play_deals, require_distinct_matches
from manabot.eval.pairing import PairingSpec
from manabot.infra.identity import StrictModel
from manabot.infra.provenance import process_fingerprints, source_bundle_sha256
from manabot.pools import Pool
from manabot.recipes.tla_trophy_pools import (
    ROOT,
    corpus_input,
    corpus_path,
    deck,
    read_pools,
    unsupported_pool_cards,
)
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.matchup import DeckMatchup
from manabot.sim.registration import EvalPrecision
import managym

ARENA = "tla-trophy-standing"
HEURISTIC: dict[str, str | int] = {
    "kind": "heuristic",
    "max_actions": 64,
    "action_overflow": "first-legal",
}


class Deal(StrictModel):
    first: int
    second: int
    seed: int
    # Keep float32's stored seating keys stable.
    precision: EvalPrecision = Field(
        default="float32", exclude_if=lambda value: value == "float32"
    )


def held_out_deal(index: int, precision: EvalPrecision = "float32") -> Deal:
    return Deal(
        first=index * 2, second=index * 2 + 1, seed=40900 + index, precision=precision
    )


def held_out_pairing(
    deal: Deal,
    path: Path,
    corpus_sha256: str,
    *,
    arena: str = ARENA,
) -> PairingSpec:
    """Resolve positions in the verified held-out split and admit those pools."""
    pools = read_pools(path, corpus_sha256, "held_out")
    for position in (deal.first, deal.second):
        if not 0 <= position < len(pools):
            raise ValueError(
                f"held-out pool position {position} is outside the {len(pools)}-pool split"
            )
    return pool_pairing(
        deal, pools[deal.first], pools[deal.second], corpus_sha256, arena
    )


def filtered_pool_pairing(
    deal: Deal,
    pools: tuple[Pool, ...],
    corpus_sha256: str,
    *,
    arena: str = "tla-trophies",
) -> PairingSpec:
    """Resolve a schedule whose positions were assigned after filtering pools."""
    return pool_pairing(
        deal, pools[deal.first], pools[deal.second], corpus_sha256, arena
    )


def pool_pairing(
    deal: Deal, first: Pool, second: Pool, corpus_sha256: str, arena: str
) -> PairingSpec:
    for pool in (first, second):
        unsupported = unsupported_pool_cards(pool)
        if unsupported:
            raise ValueError(
                f"pool {pool.id} has unsupported cards: {', '.join(unsupported)}"
            )
    matchup = DeckMatchup(
        population_sha256=corpus_sha256,
        entries=(first.id, second.id),
        lists=(deck(first), deck(second)),
        decklists="closed",
    )
    return PairingSpec(
        matchup=matchup,
        deal=deal.seed,
        matchup_mode="cross",
        game_seconds=120,
        arena=arena,
        precision=deal.precision,
    )


def trophy_heuristic(version: str | None) -> Code:
    config = HEURISTIC if version is None else {**HEURISTIC, "version": version}
    return Code(name="heuristic", source=heuristic_source_paths(), config=config)


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    path = corpus_path()
    corpus_sha256 = corpus_input().sha256
    read_pools(path, corpus_sha256, "held_out")
    require_distinct_matches(matches)
    uses_scene = cache(checkpoint_uses_scene)
    target_for = cache(select_device)
    groups: dict[EvalTarget, list[Match[Deal]]] = defaultdict(list)
    for match in matches:
        try:
            target = target_for(scene=match_uses_scene(match, uses_scene))
        except Exception as error:
            emit(match, error)
        else:
            groups[target].append(match)

    def pairing_spec(match: Match[Deal]) -> PairingSpec:
        return held_out_pairing(Deal.model_validate(match.config), path, corpus_sha256)

    fingerprints = process_fingerprints()
    for target, group in groups.items():
        execution = {
            **fingerprints,
            "backend": "mlx" if target == "mlx" else "torch",
            "device": "mps" if target == "mlx" else target,
        }

        def emit_result(
            match: Match[Deal], result: Tables | Result | Exception
        ) -> None:
            if isinstance(result, Result):
                result = replace(result, execution={**result.execution, **execution})
            emit(match, result)

        play_deals(group, emit_result, pairing_spec, policies=resident_policies(target))


def scoring_sources() -> list[Path]:
    """Tracked scorer and engine code, also readable in Etude's source archive."""
    paths = (
        "manabot/backends",
        "manabot/env",
        # Pairing admission, game execution, replay and delivery.
        "manabot/eval/admission.py",
        "manabot/eval/agent_loader.py",
        "manabot/eval/agents.py",
        "manabot/eval/batch_play.py",
        "manabot/eval/behaviour.py",
        "manabot/eval/benchmark.py",
        "manabot/eval/card_metrics.py",
        "manabot/eval/evaluate.py",
        "manabot/eval/evaluation.py",
        "manabot/eval/game.py",
        "manabot/eval/match.py",
        "manabot/eval/models.py",
        "manabot/eval/pairing.py",
        "manabot/eval/results.py",
        "manabot/eval/tla_trophy_deals.py",
        "manabot/eval/vector.py",
        "manabot/model",
        "manabot/policy",
        "manabot/scene/__init__.py",
        "manabot/scene/checkpoint.py",
        "manabot/scene/config.py",
        "manabot/scene/evaluation.py",
        "manabot/scene/input.py",
        "manabot/scene/rows.py",
        "manabot/sim",
        "manabot/data.py",
        "manabot/infra/artifacts.py",
        "manabot/infra/config.py",
        "manabot/infra/files.py",
        "manabot/infra/identity.py",
        "manabot/infra/log.py",
        "manabot/infra/provenance.py",
        "manabot/infra/run_settings.py",
        "manabot/infra/source.py",
        "manabot/pools.py",
        "manabot/recipes/tla_trophy_pools.py",
        "manabot/semantic/learning.py",
        "manabot/semantic/policy_catalog.py",
        "manabot/verify/games.py",
        "content/semantic/current/learning_schema.json",
        "content/semantic/current/setups.json",
        "managym/Cargo.lock",
        "managym/Cargo.toml",
        "managym/extension.rs",
        "managym/src",
        "managym/state/Cargo.toml",
        "managym/state/src",
        "managym/cards/Cargo.toml",
        "managym/cards/src",
        "managym/cards/sets",
        "managym/cards/shared",
        "managym/cards/tokens",
    )
    engine_python = "managym/*.py"
    if (ROOT / ".git").exists():
        tracked = subprocess.check_output(
            ["git", "ls-files", "-z", "--", *paths, f":(glob){engine_python}"],
            cwd=ROOT,
        )
        sources = [ROOT / name for name in tracked.decode().split("\0") if name]
    else:
        sources = [
            path
            for root in (ROOT / name for name in paths)
            for path in (root.rglob("*") if root.is_dir() else (root,))
        ]
        sources.extend(ROOT.glob(engine_python))
    return [
        path
        for path in sources
        if path.suffix in {".py", ".rs", ".toml", ".lock", ".tsv", ".json"}
    ]


def trophy_environment(corpus_sha256: str) -> Environment:
    """Identify the standing arena and the code that plays its games."""
    return Environment(
        name=ARENA,
        files=source_bundle_sha256(scoring_sources()),
        config={
            "pools": corpus_sha256,
            "heuristic_version": HEURISTIC_VERSION,
            "card_digest": managym.world_identity()["card_digest"],
        },
    )
