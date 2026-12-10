"""Printed faces answer only the names asked for, from the engine's definitions."""

from fastapi.testclient import TestClient

from managym.academy import card_faces, server


def test_faces_print_cost_type_line_and_keywords_for_requested_names() -> None:
    with TestClient(server.app) as client:
        assert client.get("/api/card-faces").json() == {}
        names = [
            "Hama, the Bloodbender",
            "Island",
            "Ally Token",
            "Earth King's Lieutenant",
            "Not a card",
        ]
        faces = client.get("/api/card-faces", params={"names": names}).json()
    assert faces == {
        "Hama, the Bloodbender": {
            "cost": "{2}{U/B}{U/B}{U/B}",
            "colors": ["U", "B"],
            "type_line": "Legendary Creature — Human Warlock",
            "keywords": [],
            "power": 3,
            "toughness": 3,
        },
        "Island": {
            "cost": "",
            "colors": [],
            "type_line": "Basic Land — Island",
            "keywords": [],
            "power": None,
            "toughness": None,
        },
        "Ally Token": {
            "cost": "",
            "colors": ["W"],
            "type_line": "Token Creature — Ally",
            "keywords": [],
            "power": 1,
            "toughness": 1,
        },
        "Earth King's Lieutenant": {
            "cost": "{G}{W}",
            "colors": ["G", "W"],
            "type_line": "Creature — Human Soldier Ally",
            "keywords": ["trample"],
            "power": 1,
            "toughness": 1,
        },
    }


def test_an_artifact_creature_uses_printed_type_order() -> None:
    name = "Karn, Gilded Guardian"
    with TestClient(server.app) as client:
        face = client.get("/api/card-faces", params={"names": [name]}).json()[name]
    assert face["type_line"] == "Legendary Artifact Creature — Golem"


def test_k_rrik_prints_phyrexian_pips_and_black_color() -> None:
    name = "K'rrik, Son of Yawgmoth"
    with TestClient(server.app) as client:
        face = client.get("/api/card-faces", params={"names": [name]}).json()[name]
    assert face["cost"] == "{4}{B/P}{B/P}{B/P}"
    assert face["colors"] == ["B"]


def test_a_retired_token_name_reads_its_current_face() -> None:
    """Recordings from before CR 111.4 naming say "Ally"; the label stays."""
    with TestClient(server.app) as client:
        names = ["Ally", "Treasure", "Elf Warrior", "Island Token"]
        faces = client.get("/api/card-faces", params={"names": names}).json()
        current = client.get(
            "/api/card-faces",
            params={"names": ["Ally Token", "Treasure Token", "Elf Warrior Token"]},
        ).json()
    assert faces == {
        "Ally": current["Ally Token"],
        "Treasure": current["Treasure Token"],
        "Elf Warrior": current["Elf Warrior Token"],
    }


def test_a_name_several_tokens_share_answers_only_what_they_all_print() -> None:
    """Three Beast definitions are all "Beast Token": 3/3, 4/4 and 4/4 trample.
    The face keeps what they share and never claims one Beast's power."""
    with TestClient(server.app) as client:
        faces = client.get(
            "/api/card-faces", params={"names": ["Beast Token", "Beast"]}
        ).json()
    shared = {
        "cost": "",
        "colors": ["G"],
        "type_line": "Token Creature — Beast",
        "keywords": None,
        "power": None,
        "toughness": None,
    }
    assert faces == {"Beast Token": shared, "Beast": shared}


def test_a_name_a_card_and_a_token_share_resolves_by_request() -> None:
    """Ajani's Pridemate is a {1}{W} card and a costless token. A deck entry
    is the card; a permanent of that name may be either, or a copy of either,
    so inspecting one shows only what both print."""
    with TestClient(server.app) as client:
        card = client.get(
            "/api/card-faces", params={"names": ["Ajani's Pridemate"], "of": "card"}
        ).json()
        seen = client.get(
            "/api/card-faces", params={"names": ["Ajani's Pridemate", "Tarmogoyf"]}
        ).json()
    assert card["Ajani's Pridemate"]["cost"] == "{1}{W}"
    assert card["Ajani's Pridemate"]["type_line"] == "Creature — Cat Soldier"
    assert seen["Ajani's Pridemate"] == {
        "cost": None,
        "colors": ["W"],
        "type_line": None,
        "keywords": [],
        "power": 2,
        "toughness": 2,
    }
    # Disa's Tarmogoyf token prints the card's {1}{G}; only the type line differs.
    assert seen["Tarmogoyf"]["cost"] == "{1}{G}"
    assert seen["Tarmogoyf"]["type_line"] is None


def test_a_card_request_never_answers_a_token() -> None:
    with TestClient(server.app) as client:
        faces = client.get(
            "/api/card-faces", params={"names": ["Cadet", "Ally"], "of": "card"}
        ).json()
        seen = client.get("/api/card-faces", params={"names": ["Cadet"]}).json()
    assert faces == {}
    assert seen["Cadet"]["type_line"] == "Token Creature — Wizard Soldier"


def test_definitions_join_their_printings_by_definition_id() -> None:
    """Each Beast Token keeps its own printing and face; an emblem is found by
    the label a viewer sees though its rules name is empty; a back face is no
    deck entry."""
    beasts = card_faces.definitions_by_label()["Beast Token"]
    printed = {
        (
            item.match.face["power"],
            tuple(item.match.face["keywords"] or []),
        ): item.match.printing
        for item in beasts
    }
    assert printed == {
        (3, ()): "d02d5670-fff3-4011-8e45-e6843e4e8988",
        (4, ()): "ce45e037-5efb-4735-afee-12d7dc3127d1",
        (4, ("trample",)): "859bda9a-fa90-4ad3-b0c1-6fc62e27c12f",
    }
    assert card_faces.name_match("Emblem — Vivien Reid", "object") is not None
    assert card_faces.name_match("", "object") is None
    assert card_faces.name_match("Avatar Kuruk", "object") is not None
    assert card_faces.name_match("Avatar Kuruk", "card") is None
