"""Exercise the checker against native definitions and offline Scryfall faces."""

import gzip
import http.client
from io import BytesIO
import json
from pathlib import Path
import urllib.error

import pytest

import managym
from managym.cards.tests.cards import check_scryfall as check

ROOT = Path(__file__).resolve().parents[2]
PRINTING_ID = "aabb0000-0000-0000-0000-000000000000"


def row(key="set.front", kind="card", name="Front", index=0, **kwargs) -> dict:
    return {
        "card_def_id": index,
        "key": key,
        "scryfall_id": PRINTING_ID,
        "registry_name": name,
        "kind": kind,
        "fixture": False,
        **kwargs,
    }


def definition(name="Front", card_type="Creature", **kwargs) -> dict:
    return {
        "name": name,
        "types": {"types": [card_type]},
        "supertypes": [],
        "subtypes": [],
        "mana_cost": None,
        **kwargs,
    }


def face(name="Front", type_line="Creature", **kwargs) -> dict:
    return {
        "name": name,
        "type_line": type_line,
        "mana_cost": "",
        "colors": [],
        **kwargs,
    }


def printing(layout="normal", **kwargs) -> dict:
    return {"id": PRINTING_ID, "layout": layout, "set": "set", **kwargs}


def install_catalog(monkeypatch: pytest.MonkeyPatch, rows: list[dict]) -> None:
    monkeypatch.setattr(managym, "content_pool", lambda _: {"definitions": rows})
    monkeypatch.setattr(
        managym, "card_definitions_json", lambda: json.dumps([definition()] * len(rows))
    )


def test_compare_structured_fields_without_mana_or_color_order_artifacts() -> None:
    engine = check.engine_face(
        definition(
            supertypes=["legendary"],
            subtypes=["Golem"],
            types={"types": ["Creature", "Artifact"]},
            mana_cost={
                "cost": [0, 0, 0, 0, 0, 0, 2],
                "hybrid": [["White", "Blue"], ["White", "Blue"]],
                "monocolored_hybrid": ["Red"],
            },
            power=3,
            toughness=4,
            loyalty=0,
            defense=5,
        )
    )
    sf = face(
        type_line="Legendary  Artifact Creature — Golem",
        mana_cost="{W/U}{2/R}{W/U}{2}",
        colors=["R", "W", "U"],
        power="3",
        toughness="4",
        loyalty="0",
        defense="5",
    )
    assert check.compare_faces(engine, sf) == []
    # Repeated symbols matter, and a future unsupported symbol must not disappear.
    sf.update(
        name="Other",
        type_line="Token Artifact Creature — Construct",
        mana_cost="{W/U}{2/R}{S}{2}",
        colors=["R", "U"],
        power="4",
        toughness="5",
        loyalty=None,
        defense="6",
    )
    assert check.compare_faces(engine, sf) == [
        "name is 'Front', Scryfall has 'Other'",
        "type_line is 'Legendary Artifact Creature — Golem', "
        "Scryfall has 'Token Artifact Creature — Construct'",
        "mana_cost is '{2}{W/U}{W/U}{2/R}', Scryfall has '{W/U}{2/R}{S}{2}'",
        "colors is ['W', 'U', 'R'], Scryfall has ['R', 'U']",
        "power is '3', Scryfall has '4'",
        "toughness is '4', Scryfall has '5'",
        "loyalty is 0, Scryfall has None",
        "defense is 5, Scryfall has '6'",
    ]


def test_zero_cost_is_not_absent_and_empty_color_override_is_colorless() -> None:
    cost = {"cost": [0] * 7, "mana_value": 0}
    engine = check.engine_face(definition(mana_cost=cost))
    assert check.compare_faces(engine, face(mana_cost="{0}")) == []
    assert check.compare_faces(engine, face(mana_cost=None)) == [
        "mana_cost is '{0}', Scryfall has None"
    ]
    cost = {"cost": [0, 0, 0, 1, 0, 0, 0], "mana_value": 1}
    devoid = check.engine_face(definition(mana_cost=cost, color_override=[]))
    assert check.compare_faces(devoid, face(mana_cost="{R}")) == []


@pytest.mark.parametrize("variable", [{"Property": {}}, "TargetDivision"])
def test_only_characteristic_defining_set_base_pt_renders_a_star(
    variable: dict | str,
) -> None:
    pt = {
        "SetBasePt": {
            "power": variable,
            "toughness": {
                "Arithmetic": {
                    "op": "Add",
                    "left": {"Fixed": 1},
                    "right": variable,
                }
            },
        }
    }
    continuous = {"characteristic_defining": True, "modifications": [pt]}
    wire = definition(statics=[{"Continuous": continuous}], power=0, toughness=0)
    assert (
        check.compare_faces(check.engine_face(wire), face(power="*", toughness="1+*"))
        == []
    )
    continuous["characteristic_defining"] = False
    assert (
        check.compare_faces(check.engine_face(wire), face(power="0", toughness="0"))
        == []
    )


@pytest.mark.parametrize("extra", [{}, {"cleave": definition("Cleaved")}])
def test_single_face_checks_set_and_printing_but_cleave_is_not_a_face(
    extra: dict,
) -> None:
    entry = check.CatalogEntry(row(), definition(**extra))
    assert check.problems(entry, printing(**face())) == []
    sf = {**printing(**face()), "id": "other", "set": "reprint"}
    assert check.problems(entry, sf) == [
        f"printing id is 'other', expected {PRINTING_ID!r}",
        "printing is from 'reprint', expected 'set'",
    ]
    sf["layout"] = "emblem"
    assert check.problems(entry, sf)[-1] == "layout 'emblem' is not a game card"
    bad = check.CatalogEntry(row(), definition(adventure=definition("Not printed")))
    assert check.problems(bad, printing(**face())) == [
        "unexpected engine adventure inset for layout 'normal'"
    ]


@pytest.mark.parametrize(
    ("layout", "modal"), [("transform", False), ("modal_dfc", True)]
)
def test_dfc_pairs_registered_back_and_checks_layout_and_each_face(
    layout: str, modal: bool
) -> None:
    front = definition(back_face="Back", modal_back=modal)
    rows = [row(), row(None, "back_face", "Back", 1)]
    back = definition("Back", "Land")
    sf = printing(layout, card_faces=[face(), face("Back", "Land")])
    (entry,) = check.build_entries(rows, [front, back])
    assert check.problems(entry, sf) == []
    front["modal_back"] = not modal
    sf["card_faces"][1]["type_line"] = "Basic Land"
    assert check.problems(entry, sf) == [
        f"modal_back must be {modal} for layout {layout!r}",
        "back: type_line is 'Land', Scryfall has 'Basic Land'",
    ]
    front["modal_back"] = modal
    front["back_face"] = "Wrong back"
    (broken,) = check.build_entries(rows, [front, back])
    assert check.problems(broken, sf) == ["cannot pair engine back face 'Wrong back'"]
    assert check.problems(entry, printing(layout, card_faces=[face()])) == [
        f"layout {layout!r} needs two Scryfall faces, found 1"
    ]


@pytest.mark.parametrize(
    ("layout", "inset", "subtypes"),
    [
        ("adventure", "adventure", ["Adventure"]),
        ("adventure", "omen", ["Omen"]),
        ("prepare", "prepared", []),
    ],
)
def test_inset_checks_main_color_and_its_own_face(
    layout: str, inset: str, subtypes: list[str]
) -> None:
    back = definition(
        "Spell",
        "Sorcery",
        subtypes=subtypes,
        mana_cost={"cost": [0, 0, 1, 0, 0, 0, 0], "mana_value": 1},
    )
    entry = check.CatalogEntry(
        row(), definition(color_override=["Green"], **{inset: back})
    )
    front = face()
    front.pop("colors")
    second = face(
        "Spell", "Sorcery" + (" — " + subtypes[0] if subtypes else ""), mana_cost="{B}"
    )
    second.pop("colors")
    sf = printing(layout, card_faces=[front, second], colors=["G"])
    assert check.problems(entry, sf) == []
    # An explicit face color, including an empty override, takes precedence over the cost.
    second["colors"] = []
    assert check.problems(entry, sf) == [f"{inset}: colors is ['B'], Scryfall has []"]
    second.pop("colors")
    second["color_indicator"] = ["R"]
    assert check.problems(entry, sf) == [
        f"{inset}: colors is ['B'], Scryfall has ['B', 'R']"
    ]
    assert check.problems(
        check.CatalogEntry(row(), entry.definition | {inset: None}), sf
    ) == [f"missing engine {inset} inset 'Spell'"]


@pytest.mark.parametrize("layout", ["normal", "meld"])
def test_meld_result_must_have_meld_layout(layout: str) -> None:
    entry = check.CatalogEntry(row(None, "meld_result"), definition())
    assert check.problems(entry, printing(layout, **face())) == (
        []
        if layout == "meld"
        else ["meld result requires layout 'meld' with no card_faces"]
    )


@pytest.mark.parametrize(
    ("key", "engine_name", "scryfall_name"),
    [("token.jace", "Jace Token", "Jace"), ("token.boo", "Boo", "Boo")],
)
def test_token_names_use_cr_111_4_and_only_token_printings(
    key: str, engine_name: str, scryfall_name: str
) -> None:
    entry = check.CatalogEntry(
        row(key, "token"), definition(engine_name, is_token=True)
    )
    sf = face(scryfall_name, "Token Creature")
    assert check.problems(entry, printing("token", **sf)) == []
    assert check.problems(entry, printing(**sf)) == ["layout 'normal' is not a token"]
    sf["type_line"] = "Creature"
    assert check.problems(entry, printing("token", **sf)) == [
        "type_line is 'Token Creature', Scryfall has 'Creature'"
    ]


def test_double_faced_token_selects_a_matching_face_not_the_combined_name() -> None:
    entry = check.CatalogEntry(
        row("token.beast", "token"), definition("Beast Token", is_token=True, power=3)
    )
    front = face("Beast", "Token Creature", power="4")
    back = face("Beast", "Token Creature", power="3")
    sf = printing("double_faced_token", name="Beast // Beast", card_faces=[front, back])
    assert check.problems(entry, sf) == []
    back["power"] = "5"
    back["toughness"] = "3"
    assert check.problems(entry, sf) == ["face 1: power is '3', Scryfall has '4'"]
    front["name"], back["name"] = "A", "B"
    assert check.problems(entry, sf) == [
        "no token face named 'Beast Token' in ['A Token', 'B Token']"
    ]


@pytest.mark.parametrize("layout", ["split", "flip", "reversible_card", "other"])
def test_unsupported_multi_face_layouts_are_not_compared_as_single_faces(
    layout: str,
) -> None:
    entry = check.CatalogEntry(row(), definition())
    assert check.problems(
        entry, printing(layout, card_faces=[face(), face("Other")])
    ) == [f"layout {layout!r} has no engine face structure"]


def test_bulk_cli_filters_a_union_by_key_and_set_and_reports_missing_printings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    rows = [
        row(),
        row("other.second", index=1, scryfall_id="missing"),
        row("skip.third", index=2, scryfall_id="skipped"),
        row("set.fixture", index=3, fixture=True),
    ]
    install_catalog(monkeypatch, rows)
    monkeypatch.setattr(
        check, "fetch", lambda _: pytest.fail("bulk fetched a printing")
    )
    monkeypatch.setattr(
        check.time, "sleep", lambda _: pytest.fail("bulk waited for rate limit")
    )
    path = tmp_path / "default-cards.jsonl.gz"
    with gzip.open(path, "wt") as source:
        for sf in ({"id": "skipped"}, printing(**face())):
            source.write(json.dumps(sf) + "\n")
    args = [
        "--bulk",
        str(path),
        "--set",
        "set",
        "--key",
        "other.second",
        "--key",
        "unknown",
        "--set",
        "SET",
    ]
    assert check.main(args) == 1
    assert capsys.readouterr().out.splitlines() == [
        "unknown: no catalog printing",
        "SET: no catalog printings in set",
        "other.second: printing missing is absent from bulk",
        "checked 2 definitions, 3 problems",
    ]


def test_bulk_file_of_another_shape_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    install_catalog(monkeypatch, [row()])
    path = tmp_path / "rulings.jsonl.gz"
    for record in ({"oracle_id": "a ruling"}, ["not an object"]):
        with gzip.open(path, "wt") as source:
            source.write(json.dumps(record) + "\n")
        assert check.main(["--bulk", str(path)]) == 1
        assert capsys.readouterr().out.splitlines()[-1] == (
            "checked 0 definitions, 1 problems"
        )


@pytest.mark.parametrize(
    "failure", [urllib.error.URLError("offline"), http.client.IncompleteRead(b"{")]
)
def test_live_cli_paces_between_requests_and_continues_after_fetch_failure(
    failure: Exception,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    rows = [row("set.a", scryfall_id="failed"), row("set.b", index=1)]
    install_catalog(monkeypatch, rows)
    events = []

    def open_request(request, *, timeout):
        events.append(request.full_url)
        if request.full_url.endswith("/failed"):
            raise failure
        assert request.get_header("User-agent") == "manabot-research/0.1"
        assert request.get_header("Accept") == "application/json"
        assert timeout == 30
        return BytesIO(json.dumps(printing(**face())).encode())

    monkeypatch.setattr(check.urllib.request, "urlopen", open_request)
    monkeypatch.setattr(check.time, "sleep", events.append)
    assert check.main([]) == 1
    base = "https://api.scryfall.com/cards"
    assert events == [f"{base}/failed", 0.1, f"{base}/{PRINTING_ID}"]
    assert capsys.readouterr().out.splitlines() == [
        f"set.a: cannot fetch printing failed: {failure}",
        "checked 2 definitions, 1 problems",
    ]


def test_native_catalog_face_join_and_snapshot_agreement() -> None:
    rows = managym.content_pool(managym.WORLD_SETUP)["definitions"]
    definitions = json.loads(managym.card_definitions_json())
    entries = check.build_entries(rows, definitions)
    backs = [entry for entry in entries if entry.definition.get("back_face")]
    assert len(backs) >= 66
    assert all(entry.back_definition is not None for entry in backs)
    assert (
        sum(key in entry.definition for entry in entries for key in check.INSETS) >= 80
    )
    assert {entry.row["kind"] for entry in entries} == {"card", "token", "meld_result"}

    snapshot = json.loads(
        (ROOT / "managym/tests/fixtures/scryfall_cards.json").read_text()
    )
    issues = []
    for row_ in rows:
        if row_["fixture"] or row_["kind"] not in {"card", "back_face", "meld_result"}:
            continue
        engine = check.engine_face(definitions[row_["card_def_id"]])
        expected = snapshot[engine["name"]]
        assert engine["type_line"] == expected["type_line"], engine["name"]
        issues.extend(check.compare_faces(engine, expected, f"{engine['name']}: "))
    assert issues == [
        "Suki, Kyoshi Warrior: mana_cost is '{2}{G}{W}', Scryfall has '{2}{G/W}{G/W}'"
    ]
