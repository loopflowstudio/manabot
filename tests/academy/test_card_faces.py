"""Printed faces answer only the names asked for, from the engine's definitions."""

from fastapi.testclient import TestClient

from managym.academy import server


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


def test_a_card_keeps_its_face_when_a_token_shares_its_name() -> None:
    with TestClient(server.app) as client:
        faces = client.get(
            "/api/card-faces", params={"names": ["Ajani's Pridemate"]}
        ).json()
    assert faces["Ajani's Pridemate"]["cost"] == "{1}{W}"
    assert faces["Ajani's Pridemate"]["type_line"] == "Creature — Cat Soldier"
