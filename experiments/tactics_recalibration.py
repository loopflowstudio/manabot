"""MTG-680: 91-position TLA tactics recalibration, 38-basic shell ablation, and non-land-draw probe.

Runs three CPU-only ($0 rental) evaluations against the admitted 91-position TLA
tactics suite (81 public-information + 10 `playing_around` positions) and the 16
retained closed-decklist `tla_trophies_colab_500k_v2` checkpoints (`w64` and
`w160l8`, seed 40902, updates 0..2000):

1. `recalibrate`: score the 16 checkpoints plus `random` and `heuristic`
   baselines on all 91 TLA positions against the current plan-free concealing
   villain, emitting calibration rank correlations and a policy x category heat
   matrix (`matrix.html`, `report.md`, `results.json`).
2. `shell-ablation`: replace hero's excess basic-land filler (37-39 basics)
   with real 17Lands TLA trophy spells (leaving 17 basics on top of hero's
   library, with filler spells parked on `library_bottom`) so only hero's
   visible `decklists` observation changes, testing whether 38-basic shells
   explain the flat `w64` curve.
3. `non-land-probe`: substitute every legal TLA Limited card outside villain's
   deck into villain's unseen card on all 36 single-world TLA positions where
   villain holds a prelude-drawn card at the root (14 positions) or draws on a
   later turn before `win_by` (22 positions), measuring win breaks and trap
   reversals at the full 200k-node admission budget.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import groupby
import json
from multiprocessing.connection import Connection, wait
from pathlib import Path
from statistics import StatisticsError, correlation
from time import perf_counter
from typing import Literal

from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ObservationConfig
from manabot.infra.files import atomic_json
from manabot.infra.identity import file_sha256
from manabot.model.world import validate_agent_setup
from manabot.policy.protocol import BackendName
from manabot.sim.child import ChildProcess
from manabot.tactics.admission import SUITE_ROOT, Suite, SuitePosition, load_suite
from manabot.tactics.adversary import NODE_LIMIT, NodeLimit, Search, adversary
from manabot.tactics.calibration import (
    CalibrationCheckpoint,
    CalibrationResult,
    CheckpointScore,
    group_agreement,
    read_cohort,
    write_calibration,
)
from manabot.tactics.choices import HERO, VILLAIN, ChoiceError
from manabot.tactics.matrix import (
    MatrixEntry,
    MatrixResult,
    MatrixRow,
    score_matrix,
    write_matrix,
)
from manabot.tactics.play import (
    OpeningMainSkipped,
    Play,
    build_worlds,
    commit,
    format_card_names,
    matchup,
    play_line,
    solved,
    suite_format,
)
from manabot.tactics.position import Position, remaining_cards
from manabot.tactics.proof import first_losing_step, tested_prefix
from manabot.tactics.run import (
    OpenCheckpoint,
    PositionResult,
    SuiteResult,
    aggregate,
    aggregate_by,
    error_message,
    position_result,
)
from manabot.tactics.score import (
    DealResult,
    legal_argmax,
    score_worlds,
)
from manabot.tactics.validation import OPENING_SEED_LIMIT
from manabot.verify.text_observation import keep_opening_hands
import managym

ROOT = Path(__file__).resolve().parents[1]
TROPHY_CORPUS = ROOT / "experiments/regimes/tla-frontier-c5fba4-w64.json"
DEFAULT_OUT = ROOT / ".runs/mtg-680-recalibration"
TARGET_BASICS = 17
MIN_LIBRARY_BASICS = 11
HAND_ZONE = int(managym.ZoneEnum.HAND)
LIBRARY_ZONE = int(managym.ZoneEnum.LIBRARY)


# -- Realistic 17Lands TLA deck shell construction ----------------------------


@dataclass(frozen=True)
class ShellVariant:
    """One position with hero's 38-basic shell replaced by a real 17Lands TLA shell."""

    entry: SuitePosition
    position: Position
    seed: int
    filler: tuple[tuple[str, int], ...]
    replaced_basics: int


@cache
def trophy_decks() -> tuple[dict[str, int], ...]:
    """The 134 checked-in real 17Lands TLA trophy decks (main decks only)."""
    data = json.loads(TROPHY_CORPUS.read_bytes())
    rules = suite_format(tla=True)
    decks = [
        dict(entry["decklist"])
        for entry in data["deck_source"]["decks"]
        if not rules.issues(entry["decklist"])
    ]
    if not decks:
        raise ValueError(f"no TLA-legal trophy decks found in {TROPHY_CORPUS}")
    return tuple(decks)


def build_shell_deck(position: Position) -> tuple[dict[str, int], Counter[str]]:
    """Replace hero's excess basic filler with non-overlapping 17Lands TLA spells.

    Keeps the total deck size unchanged and leaves at least `TARGET_BASICS`
    basic lands in hero's deck (and at least `MIN_LIBRARY_BASICS` remaining
    basics in hero's library after setup). Excludes every card already in
    `position.decks.hero` so parking filler copies on `library_bottom` never
    collides with setup cards.
    """
    basics = set(managym.format.Limited.basic_cards())
    rem = remaining_cards(position.decks.hero, position.setup.hero)
    (basic,) = [name for name, count in rem.items() if count > 0]
    existing = set(position.decks.hero)
    setup_nonbasics = existing - {basic}
    current_basics = sum(
        count for name, count in position.decks.hero.items() if name in basics
    )
    target_replace = min(
        max(0, current_basics - TARGET_BASICS),
        max(0, rem[basic] - MIN_LIBRARY_BASICS),
    )

    ranked = sorted(
        trophy_decks(),
        key=lambda deck: (
            sum(1 for card in setup_nonbasics if card in deck),
            deck.get(basic, 0),
        ),
        reverse=True,
    )
    filler: Counter[str] = Counter()
    needed = target_replace
    for deck in ranked:
        if needed <= 0:
            break
        for name in sorted(deck):
            if needed <= 0:
                break
            if name in basics or name in existing or name in filler:
                continue
            take = min(deck[name], needed)
            filler[name] += take
            needed -= take

    if needed > 0:
        raise ValueError(
            f"{position.key}: could not fill {target_replace} TLA shell cards "
            f"(short by {needed})"
        )
    new_hero = Counter(position.decks.hero)
    new_hero[basic] -= target_replace
    new_hero.update(filler)
    rules = suite_format(tla=True)
    if issues := rules.issues(dict(new_hero)):
        raise ValueError(f"{position.key}: invalid shell hero deck: {issues}")
    return dict(new_hero), filler


def build_position_with_bottom(
    position: Position,
    seed: int,
    setup: managym.GameSetup,
    *,
    hero_bottom: Sequence[tuple[str, int]] = (),
    villain_bottom: Sequence[tuple[str, int]] = (),
) -> Play:
    """Build a tactics root while parking extra cards on library bottom before prelude."""
    env = managym.Env(seed=seed)
    obs = keep_opening_hands(env, env.reset(setup)[0])
    if (
        obs.turn.turn_number != 1
        or obs.turn.phase != managym.PhaseEnum.PRECOMBAT_MAIN
        or obs.agent.player_index != HERO
        or obs.action_space.action_space_type != managym.ActionSpaceEnum.PRIORITY
    ):
        raise OpeningMainSkipped(
            f"{position.key}: deal {seed} skipped hero turn-one main priority"
        )

    edit = managym.GameStateEdit
    obs = env.edit_game_state([edit.clear_hand(HERO), edit.clear_hand(VILLAIN)])

    place_edits: list[managym.GameStateEdit] = []
    for name, count in hero_bottom:
        for _ in range(count):
            place_edits.append(
                edit.move_card(HERO, name, to="library_bottom", zone="library")
            )
    for name, count in villain_bottom:
        for _ in range(count):
            place_edits.append(
                edit.move_card(VILLAIN, name, to="library_bottom", zone="library")
            )
    if position.villain_hidden_cards is not None:
        for name, count in position.villain_reserve().items():
            for _ in range(count):
                place_edits.append(
                    edit.move_card(VILLAIN, name, to="library_bottom", zone="library")
                )

    placed_specs: dict[int, list[object]] = {HERO: [], VILLAIN: []}
    attached_specs: list[tuple[int, object]] = []
    for seat, authored in (
        (HERO, position.setup.hero),
        (VILLAIN, position.setup.villain),
    ):
        for name in authored.hand:
            place_edits.append(edit.move_card(seat, name, to="hand", zone="library"))
        for name in authored.graveyard:
            place_edits.append(
                edit.move_card(seat, name, to="graveyard", zone="library")
            )
        for name in authored.exile:
            place_edits.append(edit.move_card(seat, name, to="exile", zone="library"))
        for perm in authored.battlefield:
            if perm.attached_to is not None:
                attached_specs.append((seat, perm))
                continue
            controller = (
                seat
                if perm.controller is None
                else (HERO if perm.controller == "hero" else VILLAIN)
            )
            place_edits.append(
                edit.move_to_battlefield(
                    seat,
                    perm.name,
                    zone="library",
                    controller=controller if perm.controller is not None else None,
                    ready=perm.ready,
                    tapped=perm.tapped,
                )
            )
            placed_specs[controller].append(perm)
        for token in authored.tokens:
            place_edits.append(
                edit.create_token(
                    token.key, seat, ready=token.ready, tapped=token.tapped
                )
            )
            placed_specs[seat].append(token)
        place_edits.append(edit.set_life(seat, authored.life))

    if place_edits:
        obs = env.edit_game_state(place_edits)

    attr_edits: list[managym.GameStateEdit] = []
    for seat, permanents in (
        (HERO, obs.agent_permanents),
        (VILLAIN, obs.opponent_permanents),
    ):
        for spec, perm in zip(placed_specs[seat], permanents, strict=True):
            if spec.damage:  # type: ignore[attr-defined]
                attr_edits.append(edit.set_damage(perm.id, spec.damage))  # type: ignore[attr-defined]
            for kind, count in sorted(spec.counters.items()):  # type: ignore[attr-defined]
                attr_edits.append(edit.set_counters(perm.id, kind, count))

    attached_by_controller: dict[int, list[object]] = {HERO: [], VILLAIN: []}
    counts_before = {
        HERO: len(obs.agent_permanents),
        VILLAIN: len(obs.opponent_permanents),
    }
    for seat, perm in attached_specs:
        target = perm.attached_to  # type: ignore[attr-defined]
        perms = (
            obs.agent_permanents if target.side == "hero" else obs.opponent_permanents
        )
        matches = [p.id for p in perms if p.characteristics.name == target.card]
        host_id = matches[target.index]
        controller = (
            seat
            if perm.controller is None  # type: ignore[attr-defined]
            else (HERO if perm.controller == "hero" else VILLAIN)  # type: ignore[attr-defined]
        )
        attr_edits.append(
            edit.move_to_battlefield(
                seat,
                perm.name,  # type: ignore[attr-defined]
                zone="library",
                controller=controller if perm.controller is not None else None,  # type: ignore[attr-defined]
                ready=perm.ready,  # type: ignore[attr-defined]
                tapped=perm.tapped,  # type: ignore[attr-defined]
                attached_to=host_id,
            )
        )
        attached_by_controller[controller].append(perm)

    if attr_edits:
        obs = env.edit_game_state(attr_edits)

    aura_attrs: list[managym.GameStateEdit] = []
    for seat, permanents in (
        (HERO, obs.agent_permanents[counts_before[HERO] :]),
        (VILLAIN, obs.opponent_permanents[counts_before[VILLAIN] :]),
    ):
        for spec, perm in zip(attached_by_controller[seat], permanents, strict=True):
            if spec.damage:  # type: ignore[attr-defined]
                aura_attrs.append(edit.set_damage(perm.id, spec.damage))  # type: ignore[attr-defined]
            for kind, count in sorted(spec.counters.items()):  # type: ignore[attr-defined]
                aura_attrs.append(edit.set_counters(perm.id, kind, count))
    if aura_attrs:
        obs = env.edit_game_state(aura_attrs)

    play = Play(env, obs)
    if len(obs.action_space.actions) == 1:
        play = replace(play, obs=env.step(0)[0])
    play = play_line(play, position, position.prelude)
    if play.obs.game_over or play.obs.agent.player_index != HERO:
        raise ValueError(f"{position.key}: prelude did not stop at live hero decision")
    return replace(play, line=())


def build_shell_worlds(
    variant: ShellVariant, setup: managym.GameSetup
) -> tuple[Play, ...]:
    """Build single-world or multi-world `playing_around` roots for a `ShellVariant`."""
    root = build_position_with_bottom(
        variant.position,
        variant.seed,
        setup,
        hero_bottom=variant.filler,
    )
    if variant.position.villain_hidden_cards is None:
        return (root,)
    edit = managym.GameStateEdit
    worlds: list[Play] = []
    for hand in variant.position.worlds:
        env = root.env.clone_env()
        obs = env.edit_game_state(
            [edit.move_card(VILLAIN, name, to="hand", zone="library") for name in hand]
        )
        worlds.append(Play(env, obs, root_hand=hand))
    return tuple(worlds)


def assert_decklist_only_diff(
    space: ObservationSpace,
    orig_obs: managym.Observation,
    shell_obs: managym.Observation,
    key: str,
) -> None:
    """Assert that every encoded policy table except `decklists` is invariant.

    Allows `events` to differ only in opaque object-id numbering while keeping
    identical event types, controllers, zones, kinds, and amounts.
    """
    orig_tables = encode_policy_batch(space, [orig_obs]).tables()
    shell_tables = encode_policy_batch(space, [shell_obs]).tables()
    if orig_tables.keys() != shell_tables.keys():
        raise ValueError(f"{key}: encoded observation table keys diverged")
    changed = [
        name for name in sorted(orig_tables) if orig_tables[name] != shell_tables[name]
    ]
    unexpected = [name for name in changed if name not in ("decklists", "events")]
    if unexpected or "decklists" not in changed:
        raise ValueError(
            f"{key}: expected only decklists (and opaque event ids) to change, got {changed}"
        )
    if "events" in changed:
        ev_keys = (
            "event_type",
            "controller_id",
            "from_zone",
            "to_zone",
            "source_kind",
            "target_kind",
            "amount",
        )
        orig_ev = [
            tuple(e[k] for k in ev_keys)
            for e in json.loads(orig_obs.toJSON())["recent_events"]
        ]
        shell_ev = [
            tuple(e[k] for k in ev_keys)
            for e in json.loads(shell_obs.toJSON())["recent_events"]
        ]
        if orig_ev != shell_ev:
            raise ValueError(f"{key}: recent_events structure diverged under shell")


def prepare_shell_variants(suite: Suite) -> tuple[ShellVariant, ...]:
    """Build and verify realistic 17Lands TLA shells for every position in `suite`.

    Verifies for every position that:
    1. Every encoded policy-input table except `decklists` is byte-identical
       between the authored 38-basic root and the realistic 17Lands shell root
       (and `decklists` changes).
    2. The authored `win` line still solves the first world on the chosen seed.
    """
    space = ObservationSpace(ObservationConfig())
    variants: list[ShellVariant] = []
    for entry in suite.positions:
        orig = entry.position
        orig_root = build_worlds(orig, entry.admission.seed, matchup(orig))[0]

        new_hero, filler = build_shell_deck(orig)
        shell_pos = orig.model_copy(
            update={"decks": orig.decks.model_copy(update={"hero": new_hero})}
        )
        filler_items = tuple(sorted(filler.items()))
        setup = matchup(shell_pos)

        # Prefer the exact admitted seed; fall back only on OpeningMainSkipped.
        candidate_seeds = [entry.admission.seed] + [
            s for s in range(OPENING_SEED_LIMIT) if s != entry.admission.seed
        ]
        chosen_seed: int | None = None
        for seed in candidate_seeds:
            try:
                variant = ShellVariant(
                    entry=entry,
                    position=shell_pos,
                    seed=seed,
                    filler=filler_items,
                    replaced_basics=sum(filler.values()),
                )
                worlds = build_shell_worlds(variant, setup)
            except OpeningMainSkipped:
                continue
            assert_decklist_only_diff(space, orig_root.obs, worlds[0].obs, orig.key)
            win_end = play_line(worlds[0].fork(), shell_pos, shell_pos.win)
            if not solved(win_end, shell_pos):
                raise ValueError(
                    f"{orig.key}: authored win line failed under realistic TLA shell"
                )
            chosen_seed = seed
            variants.append(variant)
            break
        if chosen_seed is None:
            raise ValueError(
                f"{orig.key}: no eligible deal seed found for realistic TLA shell"
            )
    return tuple(variants)


# -- Shell ablation worker pool -----------------------------------------------


def score_shell_entry(variant: ShellVariant, player: OpenCheckpoint) -> PositionResult:
    position = variant.position
    try:
        space = player.policy.observation_space
        if (
            player.policy.belief_count_buckets
            or player.policy.config.decision_memory != "none"
            or space.config.max_decision_records
            or space.config.decision_memory_include_own
        ):
            raise ValueError(
                "tactics requires a checkpoint without belief or decision memory"
            )
        setup = matchup(position)
        validate_agent_setup(player.policy, setup)

        def greedy(_env: managym.Env, obs: managym.Observation) -> int:
            batch = encode_policy_batch(space, [obs])
            return legal_argmax(
                player.inference.infer(batch).logits[0], batch.action_counts[0]
            )

        worlds = build_shell_worlds(variant, setup)
        ended = score_worlds(worlds, position, greedy, Search(NODE_LIMIT))
        lost = [play for play in ended if not solved(play, position)]
        deal = DealResult(
            variant.seed,
            not lost,
            (lost[0] if lost else ended[0]).line,
            tuple(play.root_hand for play in lost if play.root_hand),
        )
        return position_result(variant.entry, deals=(deal,))
    except (ValueError, RuntimeError, OSError) as error:
        return position_result(variant.entry, failed=error_message(error))


def shell_score_worker(
    connection: Connection, backend_name: BackendName, subset: str
) -> None:
    """Score `(checkpoint_path, position_key, seed, hero_deck, filler)` jobs."""
    from manabot.backends import resolve

    suite = load_suite(SUITE_ROOT, subset)  # type: ignore[arg-type]
    by_key = {entry.position.key: entry for entry in suite.positions}
    opened: tuple[Path, OpenCheckpoint | str] | None = None
    scope = ExitStack()
    try:
        while True:
            try:
                solver_str, key, seed, hero_deck, filler = connection.recv()
            except EOFError:
                return
            solver = Path(solver_str)
            entry = by_key[key]
            shell_pos = entry.position.model_copy(
                update={
                    "decks": entry.position.decks.model_copy(update={"hero": hero_deck})
                }
            )
            variant = ShellVariant(
                entry=entry,
                position=shell_pos,
                seed=seed,
                filler=filler,
                replaced_basics=sum(count for _, count in filler),
            )
            if opened is None or opened[0] != solver:
                scope.close()
                try:
                    policy, _space = resolve(backend_name).load_policy(solver)
                    inference = scope.enter_context(policy.inference_scope())
                    opened = (solver, OpenCheckpoint(policy, inference))
                except Exception as error:
                    scope.close()
                    opened = (solver, error_message(error))
            player = opened[1]
            if isinstance(player, str):
                connection.send(position_result(variant.entry, failed=player))
            else:
                connection.send(score_shell_entry(variant, player))
    finally:
        scope.close()


def score_shell_cohort(
    suite: Suite,
    variants: tuple[ShellVariant, ...],
    cohort_path: Path,
    *,
    workers: int,
    backend: BackendName = "torch",
) -> CalibrationResult:
    """Score every cohort checkpoint on the realistic TLA shell variants."""
    cohort = read_cohort(cohort_path)
    checkpoints = [cohort_path.parent / row.checkpoint for row in cohort]
    digests = [file_sha256(path) for path in checkpoints]
    jobs = [(path, variant) for path in checkpoints for variant in variants]
    payloads = [
        (
            str(path),
            variant.entry.position.key,
            variant.seed,
            variant.position.decks.hero,
            variant.filler,
        )
        for path, variant in jobs
    ]

    results: dict[int, PositionResult] = {}
    queue = deque(range(len(jobs)))
    running: dict[Connection, int] = {}

    def dispatch(connection: Connection) -> None:
        if not queue:
            return
        index = queue.popleft()
        try:
            connection.send(payloads[index])
        except OSError:
            queue.appendleft(index)
            return
        running[connection] = index

    with ExitStack() as stack:
        for _ in range(min(workers, len(jobs))):
            child = ChildProcess(
                "experiments.tactics_recalibration:shell_score_worker",
                (backend, suite.subset),
            )
            stack.callback(child.close)
            dispatch(child.connection)
        while running:
            for connection in wait(list(running)):
                index = running.pop(connection)
                try:
                    results[index] = connection.recv()
                except (EOFError, OSError):
                    results[index] = position_result(
                        jobs[index][1].entry,
                        failed="shell worker exited before reporting this position",
                    )
                    continue
                dispatch(connection)

    ordered = iter(results[i] for i in range(len(jobs)))
    rows: list[CheckpointScore] = []
    for row, path, digest in zip(cohort, checkpoints, digests, strict=True):
        pos_rows = tuple(next(ordered) for _ in variants)
        suite_result = SuiteResult(
            identity=f"tla-shell:{suite.identity}",
            solver=f"checkpoint:{path}",
            checkpoint_sha256=digest,
            backend=backend,
            positions=pos_rows,
            categories=aggregate_by(pos_rows, lambda r: r.category),
            bands=aggregate_by(pos_rows, lambda r: r.band),
            overall=aggregate(pos_rows),
            subset=suite.subset,
        )
        rows.append(CheckpointScore(row, suite_result))

    groups = tuple(
        group_agreement(name, tuple(group))
        for name, group in groupby(rows, key=lambda r: r.checkpoint.group)
    )
    return CalibrationResult(f"tla-shell:{suite.identity}", tuple(rows), groups)


# -- Single-world non-land-draw probe -----------------------------------------


ProbeKind = Literal["root_hand", "later_draw"]
ProbeOutcome = Literal[
    "still_wins",
    "win_broken_no_trap_wins",
    "trap_favored",
    "node_limit",
    "error",
]


@dataclass(frozen=True)
class NonLandProbeJob:
    position_key: str
    kind: ProbeKind
    seed: int
    card: str
    node_limit: int


@dataclass(frozen=True)
class NonLandProbeRow:
    position_key: str
    category: str
    kind: ProbeKind
    card: str
    outcome: ProbeOutcome
    nodes: int
    winning_trap: int | None = None
    error: str | None = None


def classify_single_world_targets(
    suite: Suite,
) -> tuple[list[tuple[SuitePosition, ProbeKind]], int]:
    """Identify every single-world TLA position where villain holds or draws unseen cards."""
    targets: list[tuple[SuitePosition, ProbeKind]] = []
    no_draw = 0
    for entry in suite.positions:
        pos = entry.position
        if pos.villain_hidden_cards is not None:
            continue
        root = build_position_with_bottom(pos, entry.admission.seed, matchup(pos))
        v_hand = root.obs.opponent.zone_counts[HAND_ZONE]
        turn = root.obs.turn.turn_number
        if v_hand > 0:
            targets.append((entry, "root_hand"))
        elif pos.win_by > turn:
            targets.append((entry, "later_draw"))
        else:
            no_draw += 1
    return targets, no_draw


def run_single_non_land_pair(
    entry: SuitePosition, kind: ProbeKind, card: str, *, node_limit: int = NODE_LIMIT
) -> NonLandProbeRow:
    """Substitute `card` for villain's unseen basic draw and test win vs traps."""
    pos = entry.position
    rem = remaining_cards(pos.decks.villain, pos.setup.villain)
    (basic,) = [name for name, count in rem.items() if count > 0]
    widened_v = {**pos.decks.villain, basic: pos.decks.villain[basic] - 1, card: 1}
    widened = pos.model_copy(
        update={"decks": pos.decks.model_copy(update={"villain": widened_v})}
    )
    setup = matchup(widened)
    edit = managym.GameStateEdit

    try:
        # Park candidate on library_bottom during prelude so prelude never breaks
        # on villain instant priority stops (fixing the 592 unmeasured pairs).
        candidate_seeds = [entry.admission.seed] + [
            s for s in range(OPENING_SEED_LIMIT) if s != entry.admission.seed
        ]
        root: Play | None = None
        chosen_seed: int | None = None
        for seed in candidate_seeds:
            try:
                root = build_position_with_bottom(
                    widened, seed, setup, villain_bottom=((card, 1),)
                )
                chosen_seed = seed
                break
            except OpeningMainSkipped:
                continue
        if root is None or chosen_seed is None:
            return NonLandProbeRow(
                pos.key, pos.category, kind, card, "error", 0, error="no eligible seed"
            )

        if kind == "root_hand":
            # Villain drew a basic during prelude; swap 1 hand basic for `card`.
            swap_edits = [
                edit.move_card(VILLAIN, basic, to="library_bottom", zone="hand"),
                edit.move_card(VILLAIN, card, to="hand", zone="library"),
            ]
            try:
                obs = root.env.edit_game_state(swap_edits)
                root = replace(root, obs=obs)
            except Exception as exc:
                if "suspended choices" not in str(exc) or not widened.prelude:
                    raise
                pre_pos = widened.model_copy(update={"prelude": widened.prelude[:-1]})
                pre_root = build_position_with_bottom(
                    pre_pos, chosen_seed, setup, villain_bottom=((card, 1),)
                )
                obs = pre_root.env.edit_game_state(swap_edits)
                replayed = play_line(
                    replace(pre_root, obs=obs), widened, widened.prelude[-1:]
                )
                root = replace(replayed, line=())
        else:
            # Villain hand is empty at root; place `card` on top of villain's library
            # by moving all remaining basics from library -> hand -> library_bottom.
            lib_count = root.obs.opponent.zone_counts[LIBRARY_ZONE]
            if root.obs.opponent.zone_counts[HAND_ZONE] != 0:
                raise ValueError("later_draw position unexpectedly has villain hand")
            obs = root.env.edit_game_state(
                [edit.move_card(VILLAIN, basic, to="hand", zone="library")]
                * (lib_count - 1)
                + [edit.clear_hand(VILLAIN)]
            )
            root = replace(root, obs=obs)

        search = Search(node_limit)
        # Replay hero's tested win window; check whether hero still forces a win.
        try:
            ref = play_line(root.fork(), widened, widened.win)
            window = tested_prefix(ref.line, widened.tactic_steps)
            win_lost = first_losing_step(root, window, widened, search) is not None
        except ChoiceError:
            # If villain gained a priority stop or legal change that broke replay
            # of the full reference tail, test hero's tested prefix step by step.
            play = root.fork()
            win_lost = False
            hero_done = 0
            for choice in widened.win:
                if hero_done >= widened.tactic_steps:
                    break
                if play.obs.agent.player_index != HERO:
                    # Let adversary check from current state
                    if not adversary(play, widened, search).won:
                        win_lost = True
                    break
                from manabot.tactics.choices import resolve_choice

                play = commit(play, resolve_choice(play.obs, choice))
                hero_done += 1
                if not adversary(play, widened, search).won:
                    win_lost = True
                    break
        if not win_lost:
            return NonLandProbeRow(
                pos.key, pos.category, kind, card, "still_wins", search.nodes
            )

        # Win broke: test whether any authored trap now forces a win!
        for i, trap in enumerate(widened.traps):
            try:
                trapped = play_line(root.fork(), widened, trap)
            except ChoiceError:
                continue
            if adversary(trapped, widened, search).won:
                return NonLandProbeRow(
                    pos.key,
                    pos.category,
                    kind,
                    card,
                    "trap_favored",
                    search.nodes,
                    winning_trap=i,
                )
        return NonLandProbeRow(
            pos.key,
            pos.category,
            kind,
            card,
            "win_broken_no_trap_wins",
            search.nodes,
        )
    except NodeLimit:
        return NonLandProbeRow(
            pos.key, pos.category, kind, card, "node_limit", node_limit
        )
    except Exception as error:
        return NonLandProbeRow(
            pos.key, pos.category, kind, card, "error", 0, error=error_message(error)
        )


def non_land_probe_worker(connection: Connection, subset: str) -> None:
    """Worker scoring `(position_key, kind, card, node_limit)` non-land-draw probe jobs."""
    suite = load_suite(SUITE_ROOT, subset)  # type: ignore[arg-type]
    by_key = {entry.position.key: entry for entry in suite.positions}
    while True:
        try:
            key, kind, card, node_limit = connection.recv()
        except EOFError:
            return
        connection.send(
            run_single_non_land_pair(by_key[key], kind, card, node_limit=node_limit)
        )


def run_non_land_probe(
    suite: Suite,
    *,
    workers: int,
    node_limit: int = NODE_LIMIT,
    max_positions: int | None = None,
    max_cards: int | None = None,
) -> dict[str, object]:
    """Run the non-land-draw probe across all 36 single-world draw-capable TLA positions."""
    t0 = perf_counter()
    targets, no_draw = classify_single_world_targets(suite)
    if max_positions is not None:
        # Interleave root_hand and later_draw so small smoke runs cover both paths.
        by_type = [
            [t for t in targets if t[1] == "root_hand"],
            [t for t in targets if t[1] == "later_draw"],
        ]
        selected: list[tuple[SuitePosition, ProbeKind]] = []
        while len(selected) < max_positions and any(by_type):
            for bucket in by_type:
                if bucket and len(selected) < max_positions:
                    selected.append(bucket.pop(0))
        targets = selected
    tla_cards = sorted(format_card_names(tla=True))

    jobs: list[tuple[str, ProbeKind, str, int]] = []
    for entry, kind in targets:
        candidates = [c for c in tla_cards if c not in entry.position.decks.villain]
        if max_cards is not None:
            candidates = candidates[:max_cards]
        for card in candidates:
            jobs.append((entry.position.key, kind, card, node_limit))

    rows: dict[int, NonLandProbeRow] = {}
    queue = deque(range(len(jobs)))
    running: dict[Connection, int] = {}

    def dispatch(connection: Connection) -> None:
        if not queue:
            return
        index = queue.popleft()
        try:
            connection.send(jobs[index])
        except OSError:
            queue.appendleft(index)
            return
        running[connection] = index

    with ExitStack() as stack:
        for _ in range(min(workers, max(1, len(jobs)))):
            child = ChildProcess(
                "experiments.tactics_recalibration:non_land_probe_worker",
                (suite.subset,),
            )
            stack.callback(child.close)
            dispatch(child.connection)
        while running:
            for connection in wait(list(running)):
                index = running.pop(connection)
                try:
                    rows[index] = connection.recv()
                except (EOFError, OSError):
                    key, kind, card, _ = jobs[index]
                    rows[index] = NonLandProbeRow(
                        key,
                        key.split("/")[0],
                        kind,
                        card,
                        "error",
                        0,
                        error="probe worker exited before reporting",
                    )
                    continue
                dispatch(connection)

    ordered = [rows[i] for i in range(len(jobs))]
    by_kind: dict[str, Counter[str]] = {
        "root_hand": Counter(),
        "later_draw": Counter(),
    }
    by_position: dict[str, dict[str, object]] = {}
    trap_reversals: list[dict[str, object]] = []
    node_limits: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for row in ordered:
        by_kind[row.kind][row.outcome] += 1
        bucket = by_position.setdefault(
            row.position_key,
            {
                "category": row.category,
                "kind": row.kind,
                "counts": Counter(),
                "win_broken_cards": [],
                "trap_favored": [],
            },
        )
        bucket["counts"][row.outcome] += 1  # type: ignore[index]
        if row.outcome == "win_broken_no_trap_wins":
            bucket["win_broken_cards"].append(row.card)  # type: ignore[attr-defined]
        elif row.outcome == "trap_favored":
            rec = asdict(row)
            bucket["trap_favored"].append(rec)  # type: ignore[attr-defined]
            trap_reversals.append(rec)
        elif row.outcome == "node_limit":
            node_limits.append(asdict(row))
        elif row.outcome == "error":
            errors.append(asdict(row))

    for bucket in by_position.values():
        bucket["counts"] = dict(bucket["counts"])  # type: ignore[arg-type]

    return {
        "suite_identity": suite.identity,
        "subset": suite.subset,
        "node_limit": node_limit,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "single_world_positions": {
            "root_hand": sum(1 for _, k in targets if k == "root_hand"),
            "later_draw": sum(1 for _, k in targets if k == "later_draw"),
            "no_draw_skipped": no_draw,
        },
        "total_pairs": len(ordered),
        "summary_by_kind": {k: dict(v) for k, v in by_kind.items()},
        "trap_reversals": trap_reversals,
        "node_limits": node_limits,
        "errors": errors,
        "positions": by_position,
    }


# -- Paired comparison summaries ----------------------------------------------


def summarize_shell_comparison(
    authored: CalibrationResult, shell: CalibrationResult
) -> dict[str, object]:
    """Compare authored 38-basic vs realistic 17Lands TLA shell per checkpoint and group."""
    paired_rows: list[dict[str, object]] = []
    for a_row, s_row in zip(authored.checkpoints, shell.checkpoints, strict=True):
        assert a_row.checkpoint.label == s_row.checkpoint.label
        gained: list[str] = []
        lost: list[str] = []
        action_flips = 0
        for a_pos, s_pos in zip(
            a_row.score.positions, s_row.score.positions, strict=True
        ):
            assert a_pos.position == s_pos.position
            a_ok = bool(a_pos.solved)
            s_ok = bool(s_pos.solved)
            if not a_ok and s_ok:
                gained.append(a_pos.position)
            elif a_ok and not s_ok:
                lost.append(a_pos.position)
            if a_pos.deals and s_pos.deals:
                a_act = a_pos.deals[0].line[0] if a_pos.deals[0].line else None
                s_act = s_pos.deals[0].line[0] if s_pos.deals[0].line else None
                a_first = (
                    (
                        a_act.action_type,
                        a_act.subjects,
                        a_act.description,
                        a_act.declared,
                        a_act.mode,
                    )
                    if a_act is not None
                    else None
                )
                s_first = (
                    (
                        s_act.action_type,
                        s_act.subjects,
                        s_act.description,
                        s_act.declared,
                        s_act.mode,
                    )
                    if s_act is not None
                    else None
                )
                if a_first != s_first:
                    action_flips += 1
        a_rate = a_row.solve_rate or 0.0
        s_rate = s_row.solve_rate or 0.0
        paired_rows.append(
            {
                "label": a_row.checkpoint.label,
                "group": a_row.checkpoint.group,
                "update": a_row.checkpoint.update,
                "held_out_win_rate": a_row.checkpoint.held_out_win_rate,
                "authored_solved": a_row.score.overall.solved
                if a_row.score.overall
                else 0,
                "shell_solved": s_row.score.overall.solved
                if s_row.score.overall
                else 0,
                "positions": len(a_row.score.positions),
                "authored_rate": a_rate,
                "shell_rate": s_rate,
                "delta_pp": round((s_rate - a_rate) * 100.0, 2),
                "gained_count": len(gained),
                "lost_count": len(lost),
                "root_action_flips": action_flips,
                "gained": gained,
                "lost": lost,
            }
        )

    def sub_rho(result: CalibrationResult, predicate) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for name, grp in groupby(result.checkpoints, key=lambda r: r.checkpoint.group):
            items = list(grp)
            rates = []
            held = []
            for item in items:
                subset_rows = [p for p in item.score.positions if predicate(p)]
                agg = aggregate(subset_rows)
                rates.append(agg.rate if agg is not None else 0.0)
                held.append(item.checkpoint.held_out_win_rate)
            try:
                out[name] = correlation(rates, held, method="ranked")
            except StatisticsError:
                out[name] = None
        return out

    return {
        "authored_groups": [asdict(g) for g in authored.groups],
        "shell_groups": [asdict(g) for g in shell.groups],
        "authored_public81_rho": sub_rho(
            authored, lambda p: p.category != "playing_around"
        ),
        "shell_public81_rho": sub_rho(shell, lambda p: p.category != "playing_around"),
        "authored_playing_around10_rho": sub_rho(
            authored, lambda p: p.category == "playing_around"
        ),
        "shell_playing_around10_rho": sub_rho(
            shell, lambda p: p.category == "playing_around"
        ),
        "checkpoints": paired_rows,
    }


def calibration_from_matrix(
    suite: Suite,
    cohort: tuple[CalibrationCheckpoint, ...],
    matrix: MatrixResult,
) -> CalibrationResult:
    """Extract a `CalibrationResult` from the checkpoint rows of a scored `MatrixResult`."""
    by_label = {row.label: row.score for row in matrix.rows}
    scored = tuple(CheckpointScore(cp, by_label[cp.label]) for cp in cohort)
    groups = tuple(
        group_agreement(name, tuple(grp))
        for name, grp in groupby(scored, key=lambda r: r.checkpoint.group)
    )
    return CalibrationResult(suite.identity, scored, groups)


# -- CLI ----------------------------------------------------------------------


def run_recalibrate(
    suite: Suite,
    cohort_path: Path,
    out: Path,
    *,
    workers: int,
    backend: BackendName,
) -> tuple[MatrixResult, CalibrationResult]:
    t0 = perf_counter()
    cohort = read_cohort(cohort_path)
    entries = (
        MatrixEntry("random", "random", group="baseline"),
        MatrixEntry("heuristic", "heuristic", group="baseline"),
        *(
            MatrixEntry(row.label, cohort_path.parent / row.checkpoint, group=row.group)
            for row in cohort
        ),
    )
    matrix = score_matrix(suite, entries, workers=workers, backend=backend)
    write_matrix(out / "matrix-38basic", matrix)
    calibration = calibration_from_matrix(suite, cohort, matrix)
    write_calibration(out / "calibration-38basic", calibration)
    elapsed = perf_counter() - t0
    atomic_json(
        out / "recalibrate_meta.json",
        {
            "suite_identity": suite.identity,
            "subset": suite.subset,
            "positions": len(suite.positions),
            "workers": workers,
            "backend": backend,
            "elapsed_seconds": round(elapsed, 2),
        },
    )
    return matrix, calibration


def run_shell_ablation(
    suite: Suite,
    cohort_path: Path,
    out: Path,
    *,
    workers: int,
    backend: BackendName,
    authored: CalibrationResult | None = None,
) -> dict[str, object]:
    t0 = perf_counter()
    variants = prepare_shell_variants(suite)
    shell_cal = score_shell_cohort(
        suite, variants, cohort_path, workers=workers, backend=backend
    )
    write_calibration(out / "calibration-tla-shell", shell_cal)
    shell_matrix = MatrixResult(
        suite_identity=f"tla-shell:{suite.identity}",
        subset=suite.subset,
        categories=tuple(sorted({e.position.category for e in suite.positions})),
        rows=tuple(
            MatrixRow(r.checkpoint.label, r.checkpoint.group, r.score)
            for r in shell_cal.checkpoints
        ),
    )
    write_matrix(out / "matrix-tla-shell", shell_matrix)

    payload: dict[str, object] = {
        "suite_identity": suite.identity,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "positions": len(variants),
        "seed_changes": [
            {
                "position": v.entry.position.key,
                "authored_seed": v.entry.admission.seed,
                "shell_seed": v.seed,
            }
            for v in variants
            if v.seed != v.entry.admission.seed
        ],
        "shell_groups": [asdict(g) for g in shell_cal.groups],
    }
    if authored is not None:
        payload["comparison"] = summarize_shell_comparison(authored, shell_cal)
    atomic_json(out / "shell_ablation.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("recalibrate", "shell-ablation", "all"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoints", type=Path, required=True)
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--backend", choices=("torch", "mlx"), default="torch")

    probe_p = sub.add_parser("non-land-probe")
    probe_p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    probe_p.add_argument("--workers", type=int, default=4)
    probe_p.add_argument("--node-limit", type=int, default=NODE_LIMIT)
    probe_p.add_argument("--max-positions", type=int, default=None)
    probe_p.add_argument("--max-cards", type=int, default=None)

    smoke_p = sub.add_parser(
        "smoke",
        help="Verify shell invariance across all 91 TLA positions and smoke-test the non-land probe (no checkpoints scored)",
    )
    smoke_p.add_argument("--workers", type=int, default=2)

    args = parser.parse_args(argv)
    suite = load_suite(SUITE_ROOT, "tla")

    if args.command == "smoke":
        t0 = perf_counter()
        variants = prepare_shell_variants(suite)
        seed_changes = sum(v.seed != v.entry.admission.seed for v in variants)
        probe = run_non_land_probe(
            suite, workers=args.workers, max_positions=2, max_cards=4
        )
        print(
            json.dumps(
                {
                    "suite_identity": suite.identity,
                    "tla_positions": len(suite.positions),
                    "shell_variants_verified": len(variants),
                    "shell_seed_changes": seed_changes,
                    "probe_smoke": {
                        "total_pairs": probe["total_pairs"],
                        "summary_by_kind": probe["summary_by_kind"],
                        "errors": probe["errors"],
                    },
                    "elapsed_seconds": round(perf_counter() - t0, 2),
                },
                indent=2,
            )
        )
        return 1 if probe["errors"] else 0

    if args.command == "recalibrate":
        _, cal = run_recalibrate(
            suite,
            args.checkpoints,
            args.out,
            workers=args.workers,
            backend=args.backend,
        )
        print(json.dumps([asdict(g) for g in cal.groups], indent=2))
        return 0 if cal.verdict != "incomplete" else 1

    if args.command == "shell-ablation":
        summary = run_shell_ablation(
            suite,
            args.checkpoints,
            args.out,
            workers=args.workers,
            backend=args.backend,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "non-land-probe":
        result = run_non_land_probe(
            suite,
            workers=args.workers,
            node_limit=args.node_limit,
            max_positions=args.max_positions,
            max_cards=args.max_cards,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        atomic_json(args.out / "non_land_probe.json", result)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "elapsed_seconds",
                        "single_world_positions",
                        "total_pairs",
                        "summary_by_kind",
                    )
                },
                indent=2,
            )
        )
        return 1 if result["errors"] else 0

    if args.command == "all":
        _, cal = run_recalibrate(
            suite,
            args.checkpoints,
            args.out,
            workers=args.workers,
            backend=args.backend,
        )
        shell_summary = run_shell_ablation(
            suite,
            args.checkpoints,
            args.out,
            workers=args.workers,
            backend=args.backend,
            authored=cal,
        )
        probe_result = run_non_land_probe(suite, workers=args.workers)
        atomic_json(args.out / "non_land_probe.json", probe_result)
        atomic_json(
            args.out / "summary.json",
            {
                "suite_identity": suite.identity,
                "recalibration_groups": [asdict(g) for g in cal.groups],
                "shell_ablation": shell_summary,
                "non_land_probe": {
                    k: probe_result[k]
                    for k in (
                        "elapsed_seconds",
                        "single_world_positions",
                        "total_pairs",
                        "summary_by_kind",
                        "trap_reversals",
                        "node_limits",
                        "errors",
                    )
                },
            },
        )
        return 0 if (cal.verdict != "incomplete" and not probe_result["errors"]) else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
