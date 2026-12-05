"""Score naming groups and leaves through entry and resolving named searches."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_text,
    columns,
    focused_target,
    hand_counts,
    literal_parts,
    object_in,
    offer_edges,
    printing,
    resolve,
    word,
)


def name_token(candidate: managym.NameCandidate) -> tuple[int, int]:
    return TOKEN_KINDS["text"], managym.catalog_token_value(candidate.name)


@torch.no_grad()
def score(policy: ScenePolicy, scene: _Scene, count: int) -> torch.Tensor:
    position = policy.prepare(scene)
    assert tuple(position.actions) == tuple(range(count))
    logits, value = policy(position)
    assert logits.shape == (count,) and logits.isfinite().all() and value.isfinite()
    return logits


def name_card(
    env: managym.Env,
    policy: ScenePolicy,
    catalog: list[managym.NameCandidate],
    name: str,
    *,
    artifact_only: bool = False,
) -> None:
    """Check and score every published offer on the route to one name."""
    wanted = next(i for i, candidate in enumerate(catalog) if candidate.name == name)
    while True:
        scene = observe(env)
        assert ask_text(scene)[0] == word("field", "name")
        raw = env.decision_observation()
        actions = raw.action_space.actions
        assert 0 < len(actions) <= managym.NAME_BRANCHING
        assert score(policy, scene, len(actions)).unique().numel() == len(actions)
        selected = None
        at_leaf = False
        for native, offer in zip(actions, offer_edges(scene), strict=True):
            (operand,) = literal_parts(offer)
            assert offer.target == offer.source
            if native.name_group is not None:
                first, last = native.name_group
                assert native.name_group_artifact_only == artifact_only
                assert operand.word == word("field", "group")
                assert operand.text == [
                    name_token(catalog[first]),
                    name_token(catalog[last]),
                ]
                if first <= wanted <= last:
                    selected = offer.offered
            else:
                row = native.name_index
                assert row is not None
                assert operand.word is None
                assert operand.text == [name_token(catalog[row])]
                if wanted == row:
                    at_leaf, selected = True, offer.offered
        assert selected is not None
        env.step(selected)
        if at_leaf:
            return
        after = env.decision_observation()
        assert [p.id for p in after.agent_permanents] == [
            p.id for p in raw.agent_permanents
        ]
        assert after.opponent.known_hand == raw.opponent.known_hand


def test_spyglass_inspects_only_on_its_question_and_keeps_its_name() -> None:
    glass, banner, koi = "Sorcerous Spyglass", "Heraldic Banner", "Giant Koi"
    env = priority_root(
        ("Disenchant", "Disenchant", "Brought Back", koi),
        ("Plains",) * 10 + (glass, banner, koi),
        opponent=("Forest",),
    )
    viewer = env.current_agent_index()
    env.scenario_clear_hand(1 - viewer)
    env.scenario_force_card_in_hand(1 - viewer, "Forest")
    env.scenario_refresh()
    (koi_permanent,) = [
        p.id
        for p in env.decision_observation().agent_permanents
        if p.characteristics.name == koi
    ]
    for entrant in (glass, banner):
        choose(env, "Disenchant")
        choose(env, entrant)
        resolve(env)
    choose(env, "Brought Back")
    choose(env, glass)
    choose(env, banner)
    resolve(env)

    catalog = managym.naming_catalog()
    names = definition_names(env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()

    def knows_forest(scene: _Scene) -> bool:
        return hand_counts(env, scene) == {"Forest": 1}

    def forest_pool(scene: _Scene) -> float:
        return sum(
            node.count
            for i, node in enumerate(scene.nodes)
            if object_in(node, "pool")
            and names.get(node.definition) == "Forest"
            and not columns(scene, i)["viewer_owns"]
        )

    def entrants(game: managym.Env) -> dict[str, str | None]:
        return {
            p.characteristics.name: p.chosen
            for p in game.observation_for_player(viewer).agent_permanents
            if p.characteristics.name in {glass, banner}
        }

    order = observe(env)
    assert ask_text(order)[0] == word("field", "order")
    assert not knows_forest(order)
    assert score(policy, order, 2).unique().numel() == 2
    orders = {
        printing(names, order, focused_target(offer)): offer.offered
        for offer in offer_edges(order)
    }
    color_first = env.clone_env()
    color_first.step(orders[banner])
    color = observe(color_first)
    assert printing(names, color, about(color)) == banner
    assert not knows_forest(color)
    choose(color_first, "Choose Red")

    name_first = env.clone_env()
    name_first.step(orders[glass])
    for branch, chosen in ((color_first, koi), (name_first, "Soul Tether")):
        naming = observe(branch)
        assert printing(names, naming, about(naming)) == glass and knows_forest(naming)
        assert forest_pool(naming) == forest_pool(order) - 1
        assert not entrants(branch)
        name_card(branch, policy, catalog, chosen)
        expected = next(name_token(card) for card in catalog if card.name == chosen)
        if branch is name_first:
            assert not entrants(branch)
            color = observe(branch)
            (selected,) = [
                edge.target
                for edge in color.edges
                if edge.source == color.ask.holder and answer(edge, "selected")
            ]
            assert printing(names, color, about(color)) == banner
            assert printing(names, color, selected) == glass
            assert any(expected in text for text in color.nodes[selected].programs)
            choose(branch, "Choose Red")

        assert entrants(branch) == {glass: f"card name {chosen}", banner: "color Red"}
        settled = observe(branch)
        assert knows_forest(settled) and forest_pool(settled) == forest_pool(naming)
        (host,) = [
            node
            for node in settled.nodes
            if object_in(node, "permanent")
            and node.definition is not None
            and names[node.definition] == glass
        ]
        assert any(expected in text for text in host.programs)
        available = branch.decision_observation().action_space.actions
        assert any(
            action.action_type == managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY
            and action.focus == [koi_permanent]
            for action in available
        ) == (chosen != koi)


def test_dispossess_names_an_artifact_before_searching_the_opponent() -> None:
    env = priority_root(("Dispossess",), ("Swamp",) * 3, opponent=("Sol Ring",))
    actor = env.current_agent_index()
    env.scenario_clear_hand(1 - actor)
    env.scenario_force_card_in_hand(1 - actor, "Sol Ring")
    env.scenario_refresh()
    choose(env, "Dispossess")
    choose(env, "Target ")
    resolve(env)

    catalog = managym.naming_catalog()
    names = definition_names(env)
    naming = observe(env)
    spell = about(naming)
    assert printing(names, naming, spell) == "Dispossess"
    (binding,) = [
        edge for edge in naming.edges if edge.source == spell and answer(edge, "target")
    ]
    assert binding.span is not None
    assert not columns(naming, binding.target)["is_viewer"]
    assert not env.decision_observation().opponent.known_hand

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    name_card(env, policy, catalog, "Sol Ring", artifact_only=True)
    search = observe(env)
    assert ask_text(search)[0] == word("variant", "ZoneType::Library")
    logits = score(policy, search, len(env.decision_observation().action_space.actions))
    hand = next(
        offer.offered
        for offer in offer_edges(search)
        if offer.target != offer.source
        and columns(search, focused_target(offer))["zone"] == 2
    )
    (finish,) = [
        offer.offered for offer in offer_edges(search) if offer.target == offer.source
    ]
    assert logits[hand] != logits[finish]
    assert (
        printing(names, search, focused_target(offer_edges(search)[hand])) == "Sol Ring"
    )
    env.step(hand)
    choose(env, "Decline / finish")
    after = env.observation_for_player(actor)
    assert any(
        card.characteristics.name == "Sol Ring" and card.zone == managym.ZoneEnum.EXILE
        for card in after.opponent_cards
    )


def test_equal_rule_printings_keep_distinct_public_names() -> None:
    names = ("Bear Cub", "Runeclaw Bear")
    env = priority_root(("Sorcerous Spyglass",), ("Plains", "Plains"))
    choose(env, "Sorcerous Spyglass")
    resolve(env)
    catalog = managym.naming_catalog()
    policy = ScenePolicy(32, 4, depth=1).eval()
    candidates = [next(card for card in catalog if card.name == name) for name in names]
    definitions = [card.definition for card in candidates]
    bear, runeclaw = definitions
    assert bear is not None and runeclaw is not None
    card_bank = policy.vocabulary.catalog.card_bank
    assert card_bank[bear] == card_bank[runeclaw]

    settled = []
    for candidate in candidates:
        game = env.clone_env()
        name_card(game, policy, catalog, candidate.name)
        scene = observe(game)
        (spyglass,) = [
            node
            for node in scene.nodes
            if object_in(node, "permanent")
            and definition_names(game).get(node.definition) == "Sorcerous Spyglass"
        ]
        assert any(name_token(candidate) in text for text in spyglass.programs)
        settled.append(scene)
    left, right = policy.prepare_many(settled)
    assert not torch.equal(left.node_text, right.node_text)
