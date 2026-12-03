"""Tests for OpponentDeckHypothesizer, viewer-safe gameplay context, and live self-play co-training."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.deck_hypothesis import (
    OpponentDeckHypothesizer,
    load_deck_hypothesizer,
    save_deck_hypothesizer,
)
from manabot.belief.deck_belief import (
    DeckEvidence,
    HiddenSlot,
    format_cards,
)
from manabot.belief.deck_gameplay import (
    JournalCursor,
    PublicEventLog,
    extract_game_trajectory,
)
from manabot.belief.deck_hypothesis import (
    DeckBeliefTraining,
    LearnedDeckBelief,
    read_deck_hypothesizer_metadata,
)
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.run_settings import RunSettings
from manabot.training.decks import UniformDecks
from manabot.training.learning import Learning
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
import managym
from managym.enums import ActionEnum, StepEnum
from managym.recording import GameEnd, GameInputs, GameRecord, PlayerSetup
from tests.fixtures.training_records import recording


def _small_format(extra: tuple[str, ...] = ()) -> managym.format.Constructed:
    return managym.format.Constructed(
        ["Sozin's Comet", "Combustion Technique", "Badgermole Cub", *extra],
        min_cards=8,
        max_copies=4,
    )


def _tiny_model(
    fmt: managym.format.Constructed | managym.format.Limited,
) -> OpponentDeckHypothesizer:
    return OpponentDeckHypothesizer(
        fmt, sem_dim=8, card_dim=16, hidden_dim=32, context_dim=16, dropout=0.0
    )


def test_sampling_respects_copy_caps_and_hidden_slots() -> None:
    fmt = _small_format()
    cards = format_cards(fmt)
    model = _tiny_model(fmt).eval()
    belief = LearnedDeckBelief(model, fmt)

    # Known 3 main + 1 sideboard of Sozin's Comet -> 0 copies remaining under 4-of cap.
    evidence = DeckEvidence(
        cards.format_identity,
        main_size=8,
        sideboard_size=1,
        known_main={"Sozin's Comet": 3, "Forest": 1},
        known_sideboard={"Sozin's Comet": 1},
    )
    batch = belief.sample(evidence, count=12, seed=7)
    assert len(batch.samples) == 12
    for sample in batch.samples:
        assert sum(sample.deck.main.values()) == 8
        assert sample.deck.main.get("Sozin's Comet", 0) == 3
        assert fmt.issues(sample.deck) == []

    # Foretold hidden slot requires at least 1 additional copy of Sozin's Comet.
    foretold = DeckEvidence(
        cards.format_identity,
        main_size=8,
        sideboard_size=0,
        known_main={"Forest": 2},
        known_sideboard={},
        hidden_slots=(HiddenSlot("foretold", ("Sozin's Comet",), 1),),
    )
    f_batch = belief.sample(foretold, count=10, seed=11)
    for sample in f_batch.samples:
        assert sample.deck.main.get("Sozin's Comet", 0) >= 1
        assert sum(sample.deck.main.values()) == 8


def test_order_bound_nll_handles_complete_unsupported_and_hidden_slots() -> None:
    fmt = _small_format()
    cards = format_cards(fmt)
    model = _tiny_model(fmt).eval()
    belief = LearnedDeckBelief(model, fmt)

    partial = DeckEvidence(cards.format_identity, 8, 0, {"Forest": 4}, {})
    complete = DeckEvidence(cards.format_identity, 8, 0, {"Forest": 8}, {})
    over_cap = DeckEvidence(cards.format_identity, 8, 0, {"Sozin's Comet": 3}, {})

    rb, iwae = belief.order_bound_nll(
        [
            (partial, {"Forest": 2, "Sozin's Comet": 2}),
            (complete, {}),
            (over_cap, {"Sozin's Comet": 2, "Forest": 3}),
        ],
        perms=4,
        seed=0,
    )
    assert math.isfinite(rb[0]) and math.isfinite(iwae[0])
    assert rb[0] > 0.0 and iwae[0] > 0.0
    assert rb[1] == 0.0 and iwae[1] == 0.0
    assert math.isinf(rb[2]) and math.isinf(iwae[2])

    foretold = DeckEvidence(
        cards.format_identity,
        8,
        0,
        {"Forest": 2},
        {},
        hidden_slots=(HiddenSlot("foretold", ("Sozin's Comet",), 1),),
    )
    with pytest.raises(ValueError, match="hidden slots"):
        belief.order_bound_nll([(foretold, {"Sozin's Comet": 1, "Forest": 5})])


def test_checkpoint_round_trip_and_key_rebinding_for_inserted_card(
    tmp_path: Path,
) -> None:
    fmt_base = _small_format()
    cards_base = format_cards(fmt_base)
    model = _tiny_model(fmt_base)
    decks = np.zeros((3, len(cards_base.keys)), dtype=np.int32)
    decks[:, 0] = 4
    decks[:, 1] = 4
    model.record_decks(decks)
    with torch.no_grad():
        model.id_bias.fill_(0.5)
        model.id_in.fill_(0.25)

    path = tmp_path / "hypothesizer.safetensors"
    meta = save_deck_hypothesizer(model, path, seen_games=3, seed=5)
    assert read_deck_hypothesizer_metadata(path) == meta
    assert meta.seen_decks == 3

    # Exact reload matches logits bit-for-bit.
    reloaded = load_deck_hypothesizer(path, fmt_base)
    known = np.zeros((1, len(cards_base.keys)), dtype=np.int32)
    cap = np.full((1, len(cards_base.keys)), 4, dtype=np.int32)
    np.testing.assert_allclose(
        model.next_card(known, cap), reloaded.next_card(known, cap), atol=1e-6
    )

    # Load into an expanded format with a brand-new unseen card -> key-bound rebinding!
    fmt_expanded = _small_format(extra=("Lightning Strike",))
    cards_exp = format_cards(fmt_expanded)
    rebound = load_deck_hypothesizer(path, fmt_expanded)
    new_idx = cards_exp.names.index("Lightning Strike")
    assert float(rebound.id_bias[new_idx].item()) == 0.0
    assert float(rebound.seen_copies[new_idx].item()) == 0.0
    # Existing cards retained their key-bound weights and frequency counts.
    old_name = cards_base.names[0]
    old_idx = cards_exp.names.index(old_name)
    assert float(rebound.id_bias[old_idx].item()) == pytest.approx(0.5)
    assert float(rebound.seen_copies[old_idx].item()) == pytest.approx(12.0)
    # Semantic fallback assigns strictly positive probability to the unseen card.
    probs = rebound.next_card(
        np.zeros((1, len(cards_exp.keys)), dtype=np.int32),
        np.full((1, len(cards_exp.keys)), 4, dtype=np.int32),
    )
    assert probs[0, new_idx] > 0.0


def test_gameplay_history_is_invariant_to_trivial_pass_dispatch() -> None:
    players = [
        managym.PlayerConfig(name, {"Mountain": 20}, {}, world=managym.WORLD_SETUP)
        for name in ("viewer", "opponent")
    ]
    setup = managym.GameSetup(players, decklists="closed")
    digests: dict[bool, str] = {}
    pass_counts: dict[bool, int] = {}
    for skip_trivial in (False, True):
        env = managym.Env(seed=42, skip_trivial=skip_trivial)
        obs, _ = env.reset(setup)
        log = PublicEventLog(name_to_idx={"Mountain": 0}, num_cards=1)
        pass_counts[skip_trivial] = 0
        while int(obs.turn.step) != StepEnum.PRECOMBAT_MAIN_STEP:
            action = obs.action_space.actions[0]
            if int(action.action_type) == ActionEnum.PRIORITY_PASS_PRIORITY:
                assert len(obs.action_space.actions) == 1
                pass_counts[skip_trivial] += 1
            log.record_action(obs, 0)
            obs, _, done, truncated, _ = env.step(0)
            assert not (done or truncated)

        before_land = len(log.kinds)
        assert int(obs.action_space.actions[0].action_type) == ActionEnum.PRIORITY_PLAY_LAND
        log.record_action(obs, 0)
        assert len(log.kinds) == before_land + 1
        digests[skip_trivial] = log.snapshot(obs, viewer=0).digest

    assert pass_counts[False] > pass_counts[True] == 0
    assert digests[False] == digests[True]


def test_gameplay_context_is_strictly_viewer_safe_and_journal_cursor_deduplicates(
    tmp_path: Path,
) -> None:
    fmt = managym.format.Limited.of_boosters(["tla"])
    cards = format_cards(fmt)
    name_to_idx = {name: i for i, name in enumerate(cards.names)}

    # Two games with the EXACT same visible turn-0 opening for viewer 0, but
    # completely different unseen opponent decks -> identical DeckGameplayContext!
    deck_viewer = {"Forest": 20, "Badgermole Cub": 20}
    deck_opp_a = {"Mountain": 20, "Combustion Technique": 20}
    deck_opp_b = {"Island": 20, "Waterbending Lesson": 20}

    def opening_context(opp_deck: dict[str, int]) -> str:
        env = managym.Env(seed=42)
        p0 = managym.PlayerConfig("v", deck_viewer, {}, world=managym.WORLD_SETUP)
        p1 = managym.PlayerConfig("o", opp_deck, {}, world=managym.WORLD_SETUP)
        obs, _ = env.reset(managym.GameSetup([p0, p1], decklists="closed"))
        # Advance to first viewer-0 acting decision with deterministic keep (action 0).
        log = PublicEventLog(name_to_idx=name_to_idx, num_cards=len(cards.names))
        if obs.agent.player_index != 0:
            log.record_action(obs, 0)
            obs, _, _, _, _ = env.step(0)
        assert obs.agent.player_index == 0
        return log.snapshot(obs, viewer=0).digest

    assert opening_context(deck_opp_a) == opening_context(deck_opp_b)

    # Play one short closed game to completion and verify extract_game_trajectory + JournalCursor.
    env = managym.Env(seed=7)
    p0 = managym.PlayerConfig("p0", deck_viewer, {}, world=managym.WORLD_SETUP)
    p1 = managym.PlayerConfig("p1", deck_opp_a, {}, world=managym.WORLD_SETUP)
    setup = managym.GameSetup([p0, p1], decklists="closed")
    obs, _ = env.reset(setup)
    actions: list[int] = []
    done = truncated = False
    while not done and not truncated and len(actions) < 400:
        actions.append(0)
        obs, _, done, truncated, _ = env.step(0)
    assert done

    game_inputs = GameInputs(
        seed=7,
        players=[
            PlayerSetup.retain(p0, "closed"),
            PlayerSetup.retain(p1, "closed"),
        ],
        actions=actions,
        end=GameEnd(status="complete", winner=env.winner_index()),
    )
    traj = extract_game_trajectory(
        game_inputs, cards, game_key="test:0", roots_per_seat=4
    )
    assert traj is not None
    assert len(traj.roots) > 0
    assert int(traj.seat_decks[0].sum()) == 40
    assert int(traj.seat_decks[1].sum()) == 40
    for root in traj.roots:
        opp_deck = traj.seat_decks[1 - root.viewer_seat]
        np.testing.assert_array_equal(root.known_main + root.residual_main, opp_deck)

    # Write to a games/*.jsonl shard and test incremental JournalCursor reading.
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    rec = GameRecord(
        mode="vector",
        operation="step",
        games=[game_inputs],
        identities={},
        context={},
        seconds=0.1,
    )
    shard = games_dir / "shard.jsonl"
    line = rec.model_dump_json(by_alias=True) + "\n"
    shard.write_text(line + line, encoding="utf-8")  # duplicate line tests dedup

    cursor = JournalCursor()
    cursor, found = cursor.read_new_games(games_dir)
    assert len(found) == 1  # deduplicated
    cursor2, found2 = cursor.read_new_games(games_dir)
    assert found2 == []


def test_self_play_deck_belief_is_decoupled_and_resumes_deterministically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabling deck_belief in self_play keeps RL policy weights bit-identical."""
    from manabot.backends import resolve

    backend = resolve("torch")
    decks = (
        managym.Deck({"Forest": 18, "Badgermole Cub": 22}),
        managym.Deck({"Mountain": 18, "Combustion Technique": 22}),
    )
    deck_source = UniformDecks(decks=decks, decklists="closed")
    base_settings = SelfPlay(
        deck_source=deck_source,
        observation=ObservationConfig(),
        model=ModelConfig(
            hidden_dim=16,
            num_attention_heads=2,
            attention_layers=1,
            world=managym.WORLD_SETUP,
        ),
        learning=Learning(
            horizon=2,
            minibatches=1,
            epochs=1,
            ema=0.99,
        ),
        streams=2,
        transitions=16,
        games_per_stream=1,
        batch_closure="complete-games",
        run_settings=RunSettings(record_games=1.0, combat_probe_every=0),
        checkpoint_every=1,
        device="cpu",
    )
    belief_cfg = DeckBeliefTraining(
        format_kind="limited_boosters",
        format_sets=("tla",),
        sem_dim=8,
        card_dim=16,
        hidden_dim=32,
        context_dim=16,
        warmup_games=1,
        steps_per_update=2,
        batch_size=8,
        prefixes_per_row=1,
        roots_per_seat=4,
    )
    with_belief_settings = base_settings.model_copy(update={"deck_belief": belief_cfg})

    out_plain = tmp_path / "plain"
    out_belief = tmp_path / "with_belief"
    out_resume = tmp_path / "with_belief_resumed"

    monkeypatch.setenv("ETUDE_OUT", str(out_plain / "out"))
    with recording(
        experiment="test",
        run="plain",
        clocks=CLOCKS,
        directory=out_plain / "track",
        seed=17,
    ) as run_a:
        ckpt_plain = self_play(base_settings, run_a, updates=2, backend=backend)

    monkeypatch.setenv("ETUDE_OUT", str(out_belief / "out"))
    with recording(
        experiment="test",
        run="belief",
        clocks=CLOCKS,
        directory=out_belief / "track",
        seed=17,
    ) as run_b:
        ckpt_belief = self_play(with_belief_settings, run_b, updates=2, backend=backend)

    # 1. RL policy checkpoints must be bit-identical with deck_belief on vs off.
    pol_a, _ = backend.load_policy(ckpt_plain)
    pol_b, _ = backend.load_policy(ckpt_belief)
    for (name_a, p_a), (name_b, p_b) in zip(
        pol_a.state_dict().items(), pol_b.state_dict().items(), strict=True
    ):
        assert name_a == name_b
        assert torch.equal(p_a, p_b), f"policy parameter {name_a} differed!"

    # 2. Sibling belief checkpoint exists, ingested real closed games, and loads cleanly.
    belief_ckpt = out_belief / "out" / "beliefs" / "00000002.safetensors"
    assert belief_ckpt.is_file()
    meta = read_deck_hypothesizer_metadata(belief_ckpt)
    assert meta.seen_games >= 2
    assert meta.seen_decks >= 4
    assert meta.fit_metrics["steps"] >= 2.0

    # 3. Deterministic resume: 1 update + resume to update 2 matches continuous 2 updates!
    monkeypatch.setenv("ETUDE_OUT", str(out_resume / "out"))
    with recording(
        experiment="test",
        run="resume",
        clocks=CLOCKS,
        directory=out_resume / "track",
        seed=17,
    ) as run_r1:
        self_play(with_belief_settings, run_r1, updates=1, backend=backend)
    with recording(
        experiment="test",
        run="resume",
        clocks=CLOCKS,
        directory=out_resume / "track",
        seed=17,
        resume=True,
    ) as run_r2:
        self_play(with_belief_settings, run_r2, updates=2, backend=backend)

    fmt = belief_cfg.build_format()
    m_full = load_deck_hypothesizer(belief_ckpt, fmt)
    m_resumed = load_deck_hypothesizer(
        out_resume / "out" / "beliefs" / "00000002.safetensors", fmt
    )
    for (k1, v1), (k2, v2) in zip(
        m_full.state_dict().items(), m_resumed.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(v1, v2), f"resumed belief tensor {k1} differed!"


def test_torch_mlx_checkpoint_and_inference_parity(tmp_path: Path) -> None:
    pytest.importorskip("mlx.core")
    from manabot.backends import resolve
    from manabot.belief.deck_gameplay import (
        BOARD_SCALAR_DIM,
        EVENT_KIND_IDS,
        DeckGameplayContext,
    )

    mlx_backend = resolve("mlx")
    fmt = _small_format()
    cards = format_cards(fmt)
    num_cards = len(cards.keys)

    torch_model = _tiny_model(fmt)
    decks = np.zeros((4, num_cards), dtype=np.int32)
    decks[:, 0] = 4
    decks[:, 1] = 4
    torch_model.record_decks(decks)
    rng = np.random.default_rng(123)
    with torch.no_grad():
        torch_model.id_in.copy_(
            torch.as_tensor(
                rng.normal(0.0, 0.2, size=tuple(torch_model.id_in.shape)),
                dtype=torch.float32,
            )
        )
        torch_model.id_out.copy_(
            torch.as_tensor(
                rng.normal(0.0, 0.2, size=tuple(torch_model.id_out.shape)),
                dtype=torch.float32,
            )
        )
        torch_model.id_bias.copy_(
            torch.as_tensor(
                rng.normal(0.0, 0.3, size=(num_cards,)), dtype=torch.float32
            )
        )
        torch_model.copy_id.copy_(
            torch.as_tensor(
                rng.normal(0.0, 0.1, size=(num_cards, 4)), dtype=torch.float32
            )
        )
        torch_model.context_to_trunk.weight.fill_(0.05)
        torch_model.copy_context.weight.fill_(0.03)
    torch_model.eval()

    torch_path = tmp_path / "torch_hyp.safetensors"
    save_deck_hypothesizer(torch_model, torch_path, seen_games=4, seed=9)
    mlx_model = mlx_backend.deck_hypothesis.load_deck_hypothesizer(
        torch_path, fmt, device="cpu"
    )

    scalars = np.linspace(0.1, 1.0, BOARD_SCALAR_DIM, dtype=np.float32)
    opp_bf = np.zeros(num_cards, dtype=np.float32)
    opp_bf[0] = 2.0
    opp_gy = np.zeros(num_cards, dtype=np.float32)
    opp_gy[1] = 1.0
    ctx = DeckGameplayContext(
        board_scalars=scalars,
        opp_battlefield_counts=opp_bf,
        opp_graveyard_counts=opp_gy,
        event_kinds=np.asarray(
            [
                EVENT_KIND_IDS["play_land"],
                EVENT_KIND_IDS["cast_spell"],
                EVENT_KIND_IDS["pass_priority"],
            ],
            dtype=np.int16,
        ),
        event_actors=np.asarray([1, 1, 0], dtype=np.int8),
        event_cards=np.asarray([0, 1, -1], dtype=np.int16),
        event_scalars=np.asarray(
            [[0.1, 0.0, 0.0], [0.2, 0.1, 0.2], [0.2, 0.3, 0.5]], dtype=np.float32
        ),
    )

    known = np.zeros((2, num_cards), dtype=np.int32)
    known[0, 0] = 2
    known[1, 1] = 1
    cap = np.full((2, num_cards), 4, dtype=np.int32)
    cap[0, 0] = 2
    cap[1, 1] = 3

    # Counts-only and gameplay-conditioned next_card parity.
    np.testing.assert_allclose(
        torch_model.next_card(known, cap),
        mlx_model.next_card(known, cap),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        torch_model.next_card(known, cap, gameplay=[ctx, None]),
        mlx_model.next_card(known, cap, gameplay=[ctx, None]),
        atol=1e-5,
    )

    # Order-bound NLL parity (both RB and IWAE).
    residual = np.zeros((2, num_cards), dtype=np.int32)
    residual[0, 1] = 2
    residual[0, 2] = 2
    residual[1, 0] = 3
    residual[1, 2] = 1
    t_rb, t_iwae = torch_model.order_bound_losses(
        known, residual, cap, gameplay=[ctx, None], perms=4, seed=7
    )
    m_rb, m_iwae = mlx_model.order_bound_losses(
        known, residual, cap, gameplay=[ctx, None], perms=4, seed=7
    )
    np.testing.assert_allclose(t_rb, m_rb, atol=1e-4)
    np.testing.assert_allclose(t_iwae, m_iwae, atol=1e-4)

    # Round-trip MLX -> Torch matches Torch logits.
    mlx_path = tmp_path / "mlx_hyp.safetensors"
    mlx_backend.deck_hypothesis.save_deck_hypothesizer(
        mlx_model, mlx_path, seen_games=4, seed=9
    )
    roundtrip = load_deck_hypothesizer(mlx_path, fmt)
    np.testing.assert_allclose(
        torch_model.next_card(known, cap, gameplay=[ctx, None]),
        roundtrip.next_card(known, cap, gameplay=[ctx, None]),
        atol=1e-5,
    )

    # Sampling and hidden-slot support on MLX.
    mlx_belief = LearnedDeckBelief(mlx_model, fmt)
    foretold = DeckEvidence(
        cards.format_identity,
        main_size=8,
        sideboard_size=0,
        known_main={"Forest": 2},
        known_sideboard={},
        hidden_slots=(HiddenSlot("foretold", ("Sozin's Comet",), 1),),
        gameplay=ctx,
    )
    batch = mlx_belief.sample(foretold, count=6, seed=11)
    assert len(batch.samples) == 6
    for sample in batch.samples:
        assert sample.deck.main.get("Sozin's Comet", 0) >= 1
        assert sum(sample.deck.main.values()) == 8

    # Key-bound rebinding for an inserted unseen card on MLX.
    fmt_expanded = _small_format(extra=("Lightning Strike",))
    cards_exp = format_cards(fmt_expanded)
    rebound = mlx_backend.deck_hypothesis.load_deck_hypothesizer(
        torch_path, fmt_expanded, device="cpu"
    )
    new_idx = cards_exp.names.index("Lightning Strike")
    old_idx = cards_exp.names.index(cards.names[0])
    assert float(rebound.id_bias[new_idx].item()) == 0.0
    assert float(rebound._seen_copies[new_idx]) == 0.0
    assert float(rebound._seen_copies[old_idx]) == pytest.approx(16.0)
    probs = rebound.next_card(
        np.zeros((1, len(cards_exp.keys)), dtype=np.int32),
        np.full((1, len(cards_exp.keys)), 4, dtype=np.int32),
    )
    assert probs[0, new_idx] > 0.0


def test_mlx_self_play_deck_belief_decoupled_and_cross_backend_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from manabot.backends import resolve
    from manabot.belief.deck_gameplay import (
        BOARD_SCALAR_DIM,
        EVENT_KIND_IDS,
        DeckGameplayContext,
        DeckTrajectoryRoot,
        GameTrajectory,
    )

    mlx_backend = resolve("mlx")
    torch_backend = resolve("torch")

    # 1. Cross-backend continuation: Torch trainer -> save -> MLX trainer -> step -> save -> Torch.
    fmt = _small_format()
    cards = format_cards(fmt)
    num_cards = len(cards.keys)
    deck_a = np.zeros(num_cards, dtype=np.int32)
    deck_a[0] = 4
    deck_a[1] = 4
    deck_b = np.zeros(num_cards, dtype=np.int32)
    deck_b[1] = 4
    deck_b[2] = 4
    known_a = np.zeros(num_cards, dtype=np.int32)
    known_a[0] = 2
    ctx = DeckGameplayContext(
        board_scalars=np.linspace(0.0, 1.0, BOARD_SCALAR_DIM, dtype=np.float32),
        opp_battlefield_counts=np.zeros(num_cards, dtype=np.float32),
        opp_graveyard_counts=np.zeros(num_cards, dtype=np.float32),
        event_kinds=np.asarray([EVENT_KIND_IDS["play_land"]], dtype=np.int16),
        event_actors=np.asarray([1], dtype=np.int8),
        event_cards=np.asarray([0], dtype=np.int16),
        event_scalars=np.asarray([[0.1, 0.0, 0.0]], dtype=np.float32),
    )
    traj = GameTrajectory(
        game_key="g:0",
        seat_decks=(deck_a, deck_b),
        roots=(
            DeckTrajectoryRoot(
                game_key="g:0",
                viewer_seat=1,
                turn=2,
                decision_index=3,
                known_main=known_a,
                known_sideboard=np.zeros(num_cards, dtype=np.int32),
                residual_main=deck_a - known_a,
                gameplay=ctx,
            ),
        ),
    )
    cfg = DeckBeliefTraining(
        format_kind="limited_boosters",
        format_sets=("tla",),
        sem_dim=8,
        card_dim=16,
        hidden_dim=32,
        context_dim=16,
        warmup_games=1,
        steps_per_update=2,
        batch_size=4,
        prefixes_per_row=1,
        roots_per_seat=2,
    )
    t_trainer = torch_backend.deck_hypothesis_fit.create_deck_hypothesis_trainer(
        cfg, seed=5, device="cpu", fmt=fmt
    )
    torch_backend.deck_hypothesis_fit.ingest_trajectories(t_trainer, [traj])
    torch_backend.deck_hypothesis_fit.train_steps(t_trainer, steps=2)
    xfer_dir = tmp_path / "xfer_t2m"
    xfer_dir.mkdir()
    torch_backend.deck_hypothesis_fit.save_trainer_state(t_trainer, xfer_dir)

    m_trainer = mlx_backend.deck_hypothesis_fit.create_deck_hypothesis_trainer(
        cfg, seed=99, device="cpu", fmt=fmt
    )
    mlx_backend.deck_hypothesis_fit.restore_trainer_state(m_trainer, xfer_dir)
    assert m_trainer.steps == t_trainer.steps == 2
    assert m_trainer.games_ingested == t_trainer.games_ingested == 1
    assert m_trainer.buffer.num_games == 1
    assert m_trainer.buffer.num_roots == 1
    probe_known = np.zeros((1, num_cards), dtype=np.int32)
    probe_cap = np.full((1, num_cards), 4, dtype=np.int32)
    np.testing.assert_allclose(
        t_trainer.model.next_card(probe_known, probe_cap),
        m_trainer.model.next_card(probe_known, probe_cap),
        atol=1e-5,
    )
    m_metrics = mlx_backend.deck_hypothesis_fit.train_steps(m_trainer, steps=2)
    assert math.isfinite(m_metrics["deck_belief/loss"])
    assert m_trainer.steps == 4

    xfer_back = tmp_path / "xfer_m2t"
    xfer_back.mkdir()
    mlx_backend.deck_hypothesis_fit.save_trainer_state(m_trainer, xfer_back)
    t_restored = torch_backend.deck_hypothesis_fit.create_deck_hypothesis_trainer(
        cfg, seed=101, device="cpu", fmt=fmt
    )
    torch_backend.deck_hypothesis_fit.restore_trainer_state(t_restored, xfer_back)
    assert t_restored.steps == 4
    t_metrics = torch_backend.deck_hypothesis_fit.train_steps(t_restored, steps=1)
    assert math.isfinite(t_metrics["deck_belief/loss"])

    # 2. MLX self_play decoupled co-training + deterministic resume.
    decks = (
        managym.Deck({"Forest": 18, "Badgermole Cub": 22}),
        managym.Deck({"Mountain": 18, "Combustion Technique": 22}),
    )
    base_settings = SelfPlay(
        deck_source=UniformDecks(decks=decks, decklists="closed"),
        observation=ObservationConfig(),
        model=ModelConfig(
            hidden_dim=16,
            num_attention_heads=2,
            attention_layers=1,
            world=managym.WORLD_SETUP,
        ),
        learning=Learning(horizon=2, minibatches=1, epochs=1, ema=0.99),
        streams=2,
        transitions=16,
        games_per_stream=1,
        batch_closure="complete-games",
        run_settings=RunSettings(record_games=1.0, combat_probe_every=0),
        checkpoint_every=1,
        device="cpu",
    )
    with_belief_settings = base_settings.model_copy(update={"deck_belief": cfg})

    out_plain = tmp_path / "mlx_plain"
    out_belief = tmp_path / "mlx_belief"
    out_resume = tmp_path / "mlx_resume"

    monkeypatch.setenv("ETUDE_OUT", str(out_plain / "out"))
    with recording(
        experiment="test",
        run="mlx_plain",
        clocks=CLOCKS,
        directory=out_plain / "track",
        seed=17,
    ) as run_a:
        ckpt_plain = self_play(base_settings, run_a, updates=2, backend=mlx_backend)

    monkeypatch.setenv("ETUDE_OUT", str(out_belief / "out"))
    with recording(
        experiment="test",
        run="mlx_belief",
        clocks=CLOCKS,
        directory=out_belief / "track",
        seed=17,
    ) as run_b:
        ckpt_belief = self_play(
            with_belief_settings, run_b, updates=2, backend=mlx_backend
        )

    pol_a, _ = mlx_backend.load_policy(ckpt_plain)
    pol_b, _ = mlx_backend.load_policy(ckpt_belief)
    for (k_a, v_a), (k_b, v_b) in zip(
        tree_flatten(pol_a.parameters()),
        tree_flatten(pol_b.parameters()),
        strict=True,
    ):
        assert k_a == k_b
        np.testing.assert_array_equal(np.asarray(v_a), np.asarray(v_b))

    belief_ckpt = out_belief / "out" / "beliefs" / "00000002.safetensors"
    assert belief_ckpt.is_file()
    meta = read_deck_hypothesizer_metadata(belief_ckpt)
    assert meta.seen_games >= 2
    assert meta.fit_metrics["steps"] >= 2.0

    monkeypatch.setenv("ETUDE_OUT", str(out_resume / "out"))
    with recording(
        experiment="test",
        run="mlx_resume",
        clocks=CLOCKS,
        directory=out_resume / "track",
        seed=17,
    ) as run_r1:
        self_play(with_belief_settings, run_r1, updates=1, backend=mlx_backend)
    with recording(
        experiment="test",
        run="mlx_resume",
        clocks=CLOCKS,
        directory=out_resume / "track",
        seed=17,
        resume=True,
    ) as run_r2:
        self_play(with_belief_settings, run_r2, updates=2, backend=mlx_backend)

    fmt_tla = cfg.build_format()
    m_full = mlx_backend.deck_hypothesis.load_deck_hypothesizer(
        belief_ckpt, fmt_tla, device="cpu"
    )
    m_resumed = mlx_backend.deck_hypothesis.load_deck_hypothesizer(
        out_resume / "out" / "beliefs" / "00000002.safetensors",
        fmt_tla,
        device="cpu",
    )
    for (k1, v1), (k2, v2) in zip(
        tree_flatten(m_full.parameters()),
        tree_flatten(m_resumed.parameters()),
        strict=True,
    ):
        assert k1 == k2
        np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
