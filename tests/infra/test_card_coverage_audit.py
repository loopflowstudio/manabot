from collections import Counter
from dataclasses import replace
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from uuid import UUID

import pytest

from scripts.cards import (
    coverage,
    coverage_records,
    limited_sheets,
    refresh_printings,
    seventeen_lands,
)
from scripts.cards.printing_records import Printing, read_printings


@pytest.fixture
def special_guests_sheet(monkeypatch):
    """Model an uncollated Special Guests sheet; the shipped DFT collation owns its."""
    sheets = (
        *limited_sheets.SHEETS,
        limited_sheets.LimitedSheet(
            "dft", "spg", "Special Guests", released_at="2025-02-14"
        ),
    )
    monkeypatch.setattr(limited_sheets, "SHEETS", sheets)
    monkeypatch.setattr(coverage_records, "SHEETS", sheets)


def identity(index):
    return str(UUID(int=index))


def printing(index, oracle, name, code, released, **changes):
    return {
        "id": identity(index),
        "oracle_id": identity(oracle),
        "name": name,
        "type_line": "Creature",
        "layout": "normal",
        "games": ["paper"],
        "set": code,
        "set_name": code.upper(),
        "set_type": "expansion",
        "released_at": released,
        "legalities": {"standard": "not_legal"},
        "booster": False,
    } | changes


def standard_problems(report):
    return [line for line in report.splitlines() if "standard_outside_targets:" in line]


STANDARD_GAPS = [
    "- standard_outside_targets: fic — 1 card (Companion)",
    "- standard_outside_targets: new — 2 cards (First Card, Second Card)",
]


@pytest.fixture
def inventory(tmp_path):
    earlier, final, fracture = "2024-01-01", "2025-06-13", "2026-10-02"
    aetherdrift = "2025-02-14"
    legal = {"legalities": {"standard": "legal"}}
    main = printing(11, 1, "Hero // Mask", "fin", final, booster=True, **legal)
    main["card_faces"] = [{"name": "Hero"}, {"name": "Mask"}]
    bulk = tmp_path / "cards.jsonl.gz"
    with gzip.open(bulk, "wt") as target:
        for row in (
            main,
            printing(21, 1, "Hero // Mask", "fin", final, booster=True, **legal),
            printing(
                29,
                13,
                "Banned Hero",
                "fin",
                final,
                booster=True,
                legalities={"standard": "banned"},
            ),
            printing(32, 16, "Meld Result", "fin", final, booster=True, **legal),
            printing(12, 2, "Relic", "fca", final),
            printing(13, 2, "Relic", "old", earlier),
            printing(14, 3, "Future Duel", "fra", fracture, **legal),
            printing(15, 4, "Guest", "spg", aetherdrift),
            printing(16, 4, "Guest", "old", earlier, games=["paper", "arena"]),
            printing(17, 5, "Other Release Guest", "spg", fracture),
            printing(30, 14, "Campus Card", "dft", aetherdrift, **legal),
            printing(31, 15, "Archive Card", "soa", aetherdrift),
            printing(18, 6, "Companion", "fic", final, **legal),
            printing(23, 10, "Old Companion", "old", earlier, **legal),
            printing(24, 10, "Old Companion", "fic", final, **legal),
            printing(25, 11, "Second Card", "new", fracture, **legal),
            printing(26, 12, "First Card", "new", fracture, **legal),
            printing(27, 12, "First Card", "new", fracture, **legal),
            printing(28, 6, "Companion", "new", fracture, **legal),
            printing(19, 7, "Unreleased", "fra", "2027-02-01", **legal),
            printing(22, 9, "Cube Card", "old", earlier),
            printing(
                20, 8, "Mountain", "fin", final, type_line="Basic Land", booster=True
            ),
        ):
            target.write(json.dumps(row) + "\n")

    return coverage_records.ReleaseInventory.load(
        bulk,
        fracture,
        {identity(15)},
        sheets=limited_sheets.SHEETS,
        collations={
            "fin": {
                identity(1): "Hero",
                identity(13): "Banned Hero",
                identity(2): "Relic",
            },
            "fra": {identity(3): "Future Duel"},
        },
    )


@pytest.fixture
def wave(tmp_path, inventory):
    wave = tmp_path / "wave"
    wave.mkdir()
    target_order = wave / "targets.tsv"
    order = (
        b"list\tkind\tlabel\r\n"
        b"fra\tstandard\tReality Fracture\r\nfin\tstandard\tFinal Fantasy\r\n"
        b"dft\tstandard\tAetherdrift\r\n"
        b"example\tcube\tExample\r\narena\tarena\tPaper Arena\r\n"
    )
    target_order.write_bytes(order)
    (wave / "review.jsonl").write_text(
        json.dumps(
            {
                "oracle_id": identity(1),
                "cohort": "already admitted",
                "defects": ["MTG-42"],
            }
        )
        + "\n"
        + json.dumps(
            {
                "oracle_id": identity(3),
                "cohort": "costs",
                "obligation": "Pay X",
                "defects": ["MTG-43"],
            }
        )
        + "\n"
    )
    cube = tmp_path / "cube.txt"
    cube.write_text("Hero\nHero // Mask\nRelic\nCube Card\nBanned Hero\n")
    coverage_records.refresh(wave, inventory, [f"example={cube}"])
    assert target_order.read_bytes() == order
    return wave


@pytest.fixture
def cards_dir(tmp_path):
    cards_dir = tmp_path / "managym/cards"
    tests = cards_dir / "tests/cards"
    tests.mkdir(parents=True)
    (tests / "fin.rs").write_text(
        '/// "Guest" docs only\nassert_card(r#"Hero"#);\nhelper("Banned Hero");'
    )
    (tests / "fca.rs").write_text('helper("Relic");')
    (tests / "old.rs").write_text('helper("Guest");')
    printings = cards_dir / "src/printings"
    printings.mkdir(parents=True)
    (printings / "fin.tsv").write_text(
        f"fin.hero\t{identity(1)}\t-\tfin\nfin.banned\t{identity(97)}\t-\t-\n"
    )
    (printings / "fca.tsv").write_text(f"fca.relic\t{identity(2)}\t-\t-\n")
    return cards_dir


POOLS_SHA256 = "a" * 64


def registered(code):
    return {
        path: {"sha256": POOLS_SHA256}
        for path in seventeen_lands.trophy_corpus_paths(code)
    }


def write_pool_cards(root, code, *cards, pools_sha256=POOLS_SHA256):
    path = root / seventeen_lands.trophy_pool_cards_path(code)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cards": cards, "pools_sha256": pools_sha256}))


@pytest.fixture
def render(cards_dir, wave, inventory, capsys, tmp_path):
    catalog = coverage.Catalog(
        [
            {"key": "fin.hero", "registry_name": "Hero", "scryfall_id": None},
            {"key": "old.guest", "registry_name": "Guest", "scryfall_id": identity(15)},
        ],
        {"fin": {"fin.hero"}, "fra": set()},
    )

    def run(
        *selected,
        bulk=inventory,
        mode="summary",
        tasks=None,
        pool=catalog,
        closed=coverage.CLOSED_LIMITED_SETS - {"dft", "fin"},
        manifest_files=None,
    ):
        if manifest_files is None:
            # Every closed set's corpus is playable unless a test says otherwise.
            manifest_files = {}
            for code in closed:
                manifest_files |= registered(code)
                if not (
                    tmp_path / seventeen_lands.trophy_pool_cards_path(code)
                ).exists():
                    write_pool_cards(tmp_path, code)
        run.failures = coverage.report(
            coverage_records.read_records(wave),
            pool,
            bulk,
            selected,
            mode,
            tasks,
            cards_dir,
            closed=closed,
            manifest_files=manifest_files,
            root=tmp_path,
        )
        return capsys.readouterr().out

    run.collation = cards_dir / "src/collation"
    run.failures = set()
    return run


@pytest.mark.usefixtures("special_guests_sheet")
def test_refresh_memberships_and_preserve_target_order(wave, inventory):
    records = coverage_records.read_records(wave)
    assert records.members["fra"] == {identity(3): "Future Duel"}
    assert records.members["fra-boosters"] == {identity(3): "Future Duel"}
    assert records.members["dft-spg"] == {identity(4): "Guest"}
    assert records.members["fin"] == {
        identity(1): "Hero // Mask",
        identity(16): "Meld Result",
    }
    assert records.members["fin-boosters"] == {
        identity(1): "Hero // Mask",
        identity(13): "Banned Hero",
        identity(2): "Relic",
    }
    assert (wave / "targets/example.tsv").read_text().splitlines()[3].split("\t") == [
        identity(1),
        "2",
        "Hero // Mask",
    ]
    order = (wave / "targets.tsv").read_bytes()
    before = {path.name: path.read_bytes() for path in (wave / "targets").glob("*.tsv")}
    coverage_records.refresh(wave, inventory, [])
    assert {
        path.name: path.read_bytes() for path in (wave / "targets").glob("*.tsv")
    } == before
    assert (wave / "targets.tsv").read_bytes() == order
    assert not (wave / "targets/arena.tsv").exists()
    assert not (wave / "targets/dft-boosters.tsv").exists()


@pytest.mark.usefixtures("special_guests_sheet")
def test_release_coverage_and_ownership(render, inventory):
    result = render(bulk=replace(inventory, booster={}))
    assert "| Standard | fin | 2 | 2 | 0 | 1 | 1 | 0 | 1 |" in result
    assert "| Limited (main) | fin-boosters | 3 | 2 | 1 | 1 | 1 | 0 | 2 |" in result
    assert "| Limited (main) | fra-boosters | 1 | 1 | 0 | 0 | 0 | 0 | 1 |" in result
    assert "| Limited (main) | dft | 1 (booster_flags_unpopulated)" in result
    assert (
        "| Limited (Special Guests) | dft-spg | 1 | 0 | 1 | 1 | 0 | 1 | 0 |" in result
    )
    assert standard_problems(result) == STANDARD_GAPS
    assert "| Stage 1 | fin-boosters | 3 | 2 |" in result
    assert "| Stage 2 | example | 4 | 1 |" in result
    assert "| old | 1 | 1 | 0 | 0 | 0 |" in result
    assert "open_defect: Hero — MTG-42" in result
    assert "missing_booster_index: dft-spg — old.guest" in result

    result = render("fin", "dft", bulk=None)
    assert (
        "| Limited (main) | fin-boosters | 3 | requires --bulk | requires --bulk | 1 | 1 | 0 | 2 |"
        in result
    )
    assert "| Limited (main) | dft | 1 (booster_flags_unpopulated)" in result


def write_collation(directory, code, *cards):
    directory.mkdir(exist_ok=True)
    (directory / f"{code}.json").write_text(
        json.dumps(
            {
                "cards": [
                    {"oracle_id": oid, "name": name, "is_basic": basic}
                    for oid, name, basic in cards
                ]
            }
        )
    )


def test_collation_gates_only_closed_or_closing_sets(render, wave):
    hero = (identity(1), "Hero // Mask", False)
    basic = (identity(90), "Plains", True)

    # In-progress set (fin is not in CLOSED_LIMITED_SETS): missing collation is
    # informational, never a problem or gate failure.
    result = render("fin", bulk=None)
    assert "Limited (collation)" not in result
    assert "## Collation status (informational)\n\n- missing_collation: fin" in result
    assert "missing_collation" not in result.split("## Problems", 1)[1]
    assert not render.failures

    # Claiming closure on an uncollated set (including one without Scryfall
    # booster flags like sos/msh) fails the collation gate in ## Problems.
    result = render("dft", bulk=None, closed={"dft"})
    assert "missing_collation: dft" in result.split("## Problems", 1)[1]
    assert render.failures == {"missing_collation: dft"}

    # With a partial collation, an in-progress set reports target mismatch and
    # missing cards as informational only.
    write_collation(render.collation, "fin", hero, basic)
    result = render("fin", bulk=None)
    assert (
        "| Limited (collation) | fin-boosters | 3 | requires --bulk | requires --bulk | 1 | 1 |"
        in result
    )
    assert result.count("Limited (collation)") == 1
    assert "missing_collation" not in result
    assert "collation_missing_cards" not in result
    assert "collation_target_mismatch: fin — 2 only in Limited targets" in result
    assert "collation_target_mismatch" not in result.split("## Problems", 1)[1]
    assert not render.failures

    # Claiming closure turns that mismatch into a failing problem.
    result = render("fin", bulk=None, closed={"fin"})
    assert (
        "collation_target_mismatch: fin — 2 only in Limited targets"
        in (result.split("## Problems", 1)[1])
    )
    assert render.failures == {
        "collation_target_mismatch: fin — 2 only in Limited targets, 0 only in collation"
    }

    write_collation(
        render.collation,
        "fin",
        hero,
        basic,
        (identity(13), "Banned Hero", False),
        (identity(2), "Relic", False),
        (identity(77), "Stray Card", False),
    )
    # Still informational while fin is in progress.
    result = render("fin", bulk=None)
    info, problems_section = result.split("## Problems", 1)
    assert "fin — 0 only in Limited targets, 1 only in collation" in info
    assert "collation_missing_cards: fin — 3 cards" in info
    assert "collation_" not in problems_section
    assert not render.failures

    # Claiming closure fails both gates.
    result = render("fin", bulk=None, closed={"fin"})
    problems_section = result.split("## Problems", 1)[1]
    assert "fin — 0 only in Limited targets, 1 only in collation" in problems_section
    assert "collation_missing_cards: fin — 3 cards" in problems_section
    assert len(render.failures) == 2

    missing = render("fin", bulk=None, mode="missing")
    assert "## Missing: fin collation" in missing
    # Cards a target list already names are listed under that target.
    assert f"| Stray Card | — | — | — | — | — | — | — | {identity(77)} |" in missing
    assert "Plains" not in missing

    # A closed set whose collation is 100% admitted and matches Limited targets
    # has zero collation problems and zero informational notes.
    full_pool = coverage.Catalog(
        [
            {"key": "fin.hero", "registry_name": "Hero", "scryfall_id": None},
            {"key": "fin.banned", "registry_name": "Banned Hero", "scryfall_id": None},
            {"key": "fca.relic", "registry_name": "Relic", "scryfall_id": None},
        ],
        {"fin": {"fin.hero", "fin.banned"}},
    )
    write_collation(
        render.collation,
        "fin",
        hero,
        basic,
        (identity(13), "Banned Hero", False),
        (identity(2), "Relic", False),
    )
    result = render("fin", bulk=None, pool=full_pool, closed={"fin"})
    assert "## Collation status (informational)" not in result
    assert "collation_" not in result.split("## Problems", 1)[1]
    assert (
        "| Limited (collation) | fin-boosters | 3 | requires --bulk | requires --bulk | 3 | 2 |"
        in result
    )
    assert "missing_booster_index: fin-boosters — fin.banned" in result
    assert not render.failures
    assert "collation_target_mismatch" not in render(
        "fin-boosters", bulk=None, pool=full_pool
    )

    (wave / "targets/fin-boosters.tsv").unlink()
    result = render("fin", bulk=None, pool=full_pool, closed={"fin"})
    assert (
        "| Limited (collation) | fin | 3 | requires --bulk | requires --bulk | 3 | 2 |"
        in result
    )
    assert render.failures == {
        "collation_target_mismatch: fin — 0 only in Limited targets, 3 only in collation"
    }


def test_trophy_corpus_gates_only_closed_or_closing_sets(render):
    paths = ", ".join(seventeen_lands.trophy_corpus_paths("dft"))
    finding = f"missing_trophy_corpus: dft — missing {paths}"

    result = render("dft", bulk=None, closed=set(), manifest_files={})
    assert f"## Trophy corpus status (informational)\n\n- {finding}" in result
    assert finding not in result.split("## Problems", 1)[1]
    assert not render.failures

    result = render("dft", bulk=None, closed={"dft"}, manifest_files={})
    assert finding in result.split("## Problems", 1)[1]
    assert finding in render.failures

    # A partial corpus names exactly what is absent; legacy sets keep old paths.
    present = registered("tla")
    del present[seventeen_lands.trophy_corpus_paths("tla").pools]
    assert coverage.trophy_corpus_problems(present, set(), "tla") == {
        "missing_trophy_corpus: tla — missing "
        "experiments/data/mtg409/pools-v2/corpus.json"
    }


@pytest.mark.parametrize(
    "record_sha256, finding",
    [
        (
            None,
            "stale_trophy_pool_cards: fin — run refresh_trophy_corpus.py "
            "--set fin --cards-only",
        ),
        (
            "b" * 64,
            "stale_trophy_pool_cards: fin — run refresh_trophy_corpus.py "
            "--set fin --cards-only",
        ),
        (
            POOLS_SHA256,
            "trophy_pool_unsupported_cards: fin — 2 cards: Missing One; Missing Two",
        ),
    ],
)
def test_pool_card_list_gates_only_closed_or_closing_sets(
    render, tmp_path, record_sha256, finding
):
    if record_sha256:
        write_pool_cards(
            tmp_path,
            "fin",
            "Hero",
            "Missing Two",
            "Missing One",
            pools_sha256=record_sha256,
        )

    result = render("fin", bulk=None, closed=set(), manifest_files=registered("fin"))
    assert f"## Trophy corpus status (informational)\n\n- {finding}" in result
    assert finding not in result.split("## Problems", 1)[1]
    assert not render.failures

    result = render("fin", bulk=None, closed={"fin"}, manifest_files=registered("fin"))
    assert finding in result.split("## Problems", 1)[1]
    assert finding in render.failures


@pytest.mark.parametrize("text", ["<<<<<<< HEAD\n", "{}", "[]"])
def test_unreadable_pool_card_list_is_stale(tmp_path, text):
    path = tmp_path / seventeen_lands.trophy_pool_cards_path("fin")
    path.parent.mkdir(parents=True)
    path.write_text(text)

    [finding] = coverage.trophy_corpus_problems(
        registered("fin"), set(), "fin", tmp_path
    )
    assert finding.startswith("stale_trophy_pool_cards: fin")


def test_coverage_report_gates_only_closed_sets_in_repo(capsys):
    records = coverage_records.read_records(coverage.RECORDS)
    codes = {
        target.slug
        for target in records.targets
        if target.kind in coverage_records.SET_KINDS
    }
    catalog = coverage.Catalog.load(None, codes)
    failures = coverage.report(
        records,
        catalog,
        None,
        (),
        "summary",
        None,
        coverage.ROOT / "managym/cards",
        manifest_files=json.loads(coverage.DATA_MANIFEST.read_bytes())["files"],
    )
    capsys.readouterr()
    assert failures == set()


def test_report_gates_only_selected_untested_cards(cards_dir, inventory, render):
    tests = cards_dir / "tests/cards"
    (tests / "fin.rs").write_text('// helper("Banned Hero");\n')
    (tests / "old.rs").write_text('helper("Banned Hero");')
    (tests / "fca.rs").write_text('helper("Banned Hero");')
    pool = coverage.Catalog(
        [
            {
                "key": "fin.banned",
                "registry_name": "Banned Hero",
                "scryfall_id": identity(29),
            },
            {
                "key": "lea.mountain",
                "registry_name": "Mountain",
                "scryfall_id": identity(20),
            },
        ],
        {},
    )
    banned = (
        "admitted_untested: fin.banned (Banned Hero) — no literal in fin.rs "
        "(also named in fca.rs, old.rs)"
    )
    basic = "admitted_untested: lea.mountain (Mountain) — no literal in lea.rs"
    for bulk in (None, inventory):
        result = render(bulk=bulk, pool=pool, closed=set())
        problems = result.split("## Problems", 1)[1]
        assert [
            line for line in problems.splitlines() if "admitted_untested" in line
        ] == [
            f"- {banned}",
            f"- {basic}",
        ]
        assert render.failures == {banned, basic}

    for target in ("fin", "fin-boosters"):
        render(target, bulk=None, pool=pool)
        assert render.failures == {banned}
    result = render("lea", bulk=None, pool=pool)
    assert "## lea — Authored set" in result
    assert render.failures == {basic}
    render("dft", bulk=None, pool=pool)
    assert not render.failures


@pytest.mark.usefixtures("special_guests_sheet")
def test_cli_reports_untested_failures_but_detail_views_do_not_gate(
    monkeypatch, tmp_path, cards_dir, wave, capsys
):
    monkeypatch.setattr(coverage, "ROOT", tmp_path)
    monkeypatch.setattr(coverage, "RECORDS", wave)
    monkeypatch.setattr(
        coverage, "CLOSED_LIMITED_SETS", coverage.CLOSED_LIMITED_SETS - {"fin"}
    )
    names = cards_dir / "tests/cards/fin.rs"
    names.unlink()
    card = {
        "key": "fin.hero",
        "registry_name": "Hero",
        "scryfall_id": None,
        "eligibility": "eligible",
    }
    snapshot = tmp_path / "catalog.json"
    snapshot.write_text(json.dumps({"pool": {"definitions": [card]}, "sets": {}}))
    argv = ["coverage.py", "report", "--set", "FIN", "--catalog-json", str(snapshot)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        coverage.main()
    failure = "admitted_untested: fin.hero (Hero) — no literal in fin.rs"
    assert error.value.code == 1
    output = capsys.readouterr()
    assert failure in output.out.split("## Problems", 1)[1]
    assert output.err.splitlines() == [failure]

    for mode in ("--missing", "--members"):
        monkeypatch.setattr(sys, "argv", [*argv, mode])
        coverage.main()
        assert not capsys.readouterr().err

    names.write_text('helper("Hero");')
    monkeypatch.setattr(sys, "argv", argv)
    coverage.main()
    output = capsys.readouterr()
    assert failure not in output.out
    assert not output.err


def test_live_catalog_has_no_admitted_untested_cards():
    catalog = coverage.Catalog.load(None, ())
    untested = coverage.untested_cards(
        catalog.definitions, coverage.ROOT / "managym/cards/tests/cards"
    )
    assert not untested, "\n".join(sorted(untested.values()))


def test_defects_and_standard_gaps_in_filtered_reports(render):
    result = render("fin", tasks=set())
    assert "| Standard | fin | 2 | 2 | 0 | 1 | 1 | 1 | 1 |" in result
    assert "stale_defect: Hero — MTG-42" in result
    assert "admitted_review" not in result
    assert standard_problems(result) == STANDARD_GAPS

    assert standard_problems(render("fra", mode="missing")) == STANDARD_GAPS

    result = render("arena", mode="members", tasks=set())
    assert f"| Guest | {identity(4)} | main | old.guest | yes | yes |" in result
    assert standard_problems(result) == STANDARD_GAPS


def test_authored_set_includes_defects_for_cards_outside_selected_lists(wave, render):
    with (wave / "review.jsonl").open("a") as review:
        review.write(
            json.dumps({"oracle_id": identity(4), "defects": ["MTG-44"]}) + "\n"
        )
    result = render("old")
    assert "## old — Authored set" in result
    assert "open_defect: Guest — MTG-44" in result
    assert "MTG-42" not in result


def test_offline_missing_shows_judgment_and_limited_only_cards(render):
    result = render("fra", bulk=None, mode="missing")
    assert (
        f"| Future Duel | fra | costs | — | — | Pay X | — | MTG-43 | {identity(3)} |"
        in result
    )

    result = render("fin", bulk=None, mode="missing")
    assert f"| Relic | fin-boosters | — | — | — | — | — | — | {identity(2)} |" in result
    assert (
        f"| Banned Hero | fin-boosters | — | — | — | — | — | — | {identity(13)} |"
        in result
    )
    assert "Hero // Mask" not in result

    empty_catalog = coverage.Catalog([], {})
    result = render("fin", bulk=None, mode="missing", pool=empty_catalog)
    assert result.count("| Hero // Mask |") == 1
    result = render("fin-boosters", bulk=None, mode="missing", pool=empty_catalog)
    assert "| Hero // Mask | fin |" in result


@pytest.mark.usefixtures("special_guests_sheet")
def test_committed_members_drive_reports_even_with_an_older_snapshot(
    wave, inventory, render
):
    sheet = wave / "targets/dft-spg.tsv"
    sheet.unlink()
    with pytest.raises(
        ValueError, match=r"dft-spg\.tsv: missing membership list; run refresh"
    ):
        coverage_records.read_records(wave)
    # A newer committed snapshot can have a member absent from the supplied bulk.
    sheet.write_text(f"oracle_id\tcopies\tname\n{identity(99)}\t1\tNew Guest\n")
    (wave / "targets/fra.tsv").write_text(
        f"oracle_id\tcopies\tname\n{identity(6)}\t1\tCompanion\n"
        f"{identity(3)}\t1\tFuture Duel\n"
    )
    for bulk_data in (None, inventory):
        result = render("fra", "dft", bulk=bulk_data)
        dates = "requires --bulk | requires --bulk" if bulk_data is None else "1 | 1"
        assert f"| Standard | fra | 2 | {dates} | 0 | 0 | 0 | 2 |" in result
        sheet_dates = (
            dates if bulk_data is None else "dates unavailable | dates unavailable"
        )
        assert (
            f"| Limited (Special Guests) | dft-spg | 1 | {sheet_dates} | 0 | 0 | 0 | 1 |"
            in result
        )
        admitted = "requires --bulk" if bulk_data is None else "2"
        assert f"| Admitted | main | {admitted} | — |" in result
        assert "| Stage 1 | fra | 2 | 2 |\n| Stage 1 | fra-boosters | 1 | 0 |" in result
        assert "| Stage 1 | dft-spg | 1 | 1 |" in result
        expected_gaps = [] if bulk_data is None else STANDARD_GAPS[1:]
        assert standard_problems(result) == expected_gaps


def test_refresh_requires_bulk_names_for_released_collation_cards(tmp_path):
    bulk = tmp_path / "cards.jsonl.gz"
    released = "2024-11-15"
    with gzip.open(bulk, "wt") as target:
        target.write(json.dumps(printing(11, 1, "Example", "fdn", released)) + "\n")

    inventory = coverage_records.ReleaseInventory.load(bulk, released, set())
    assert inventory.first_paper == {identity(1): (released, "fdn")}
    with pytest.raises(
        ValueError, match=f"fdn collation missing Oracle IDs {identity(2)}"
    ):
        coverage_records.ReleaseInventory.load(
            bulk, released, set(), collations={"fdn": {identity(2): "Not in bulk"}}
        )
    future = coverage_records.ReleaseInventory.load(
        bulk, "2024-11-14", set(), collations={"fdn": {identity(2): "Not in bulk"}}
    )
    assert "fdn" not in future.booster


def test_refresh_printings_joins_oracle_ids_reprints_and_uncollated_boosters(
    tmp_path, monkeypatch
):
    released = "2025-06-13"
    cards = [
        printing(11, 1, "Hero", "fin", released, booster=True),
        printing(12, 2, "Artificer", "bro", released, booster=True),
        printing(13, 3, "Artifact", "brr", released),
    ]
    ancestor = printing(15, 4, "Ancestor", "bro", released)
    bulk = tmp_path / "cards.jsonl.gz"
    with gzip.open(bulk, "wt") as target:
        reprint = printing(14, 1, "Hero", "vow", released)
        target.writelines(json.dumps(row) + "\n" for row in [*cards, reprint, ancestor])
    directory = tmp_path / "collation"
    write_collation(directory, "fin", (identity(1), "Hero", False))
    sheets = (
        next(sheet for sheet in limited_sheets.SHEETS if sheet.host == "bro"),
        limited_sheets.LimitedSheet("fin", "brr", "Retired selector", True),
    )
    inventory = coverage_records.ReleaseInventory.load(
        bulk,
        released,
        set(),
        sheets=sheets,
        collations=limited_sheets.collation_cards(directory),
    )
    assert inventory.booster == {"fin": {identity(1)}, "bro": {identity(2)}}
    assert inventory.sheets == {"bro-brr": {identity(3)}}

    monkeypatch.setattr(limited_sheets, "SHEETS", sheets)
    definitions = [
        {"key": key, "scryfall_id": row["id"], "eligibility": "eligible"}
        for key, row in zip(
            ("fin.hero", "bro.artificer", "brr.artifact"), cards, strict=True
        )
    ]
    out = tmp_path / "printings"
    out.mkdir()
    (out / "old.tsv").touch()
    refresh_printings.refresh(
        bulk, collation_dir=directory, out_dir=out, definitions=definitions
    )
    assert read_printings(out) == {
        "bro.artificer": Printing(identity(2), (), ("bro",)),
        "brr.artifact": Printing(identity(3), (), ("bro",)),
        "fin.hero": Printing(identity(1), ("vow",), ()),
    }
    assert {path.stem for path in out.glob("*.tsv")} == {"bro", "brr", "fin"}
    sources = (out / "sources.rs").read_text()
    assert sources.count("include_str!") == 3
    assert '("fin", include_str!("fin.tsv"))' in sources
    stable_mtime = 1_000_000_000
    for path in out.iterdir():
        os.utime(path, ns=(stable_mtime, stable_mtime))
    refresh_printings.refresh(
        bulk, collation_dir=directory, out_dir=out, definitions=definitions
    )
    assert all(path.stat().st_mtime_ns == stable_mtime for path in out.iterdir())
    definitions.append(
        {
            "key": "bro.ancestor",
            "scryfall_id": ancestor["id"],
            "eligibility": "eligible",
        }
    )
    before = (out / "bro.tsv").read_text()
    refresh_printings.refresh(
        bulk, collation_dir=directory, out_dir=out, definitions=definitions
    )
    assert (
        out / "bro.tsv"
    ).read_text() == before + f"bro.ancestor\t{identity(4)}\t-\t-\n"
    assert (out / "sources.rs").stat().st_mtime_ns == stable_mtime


@pytest.mark.parametrize(
    ("set_code", "key", "message"),
    [
        ("fin", "fin.hero", "duplicate definition key"),
        ("bro", "bro.hero", "duplicate Oracle ID"),
    ],
)
def test_printing_reader_rejects_duplicate_merge_rows(
    cards_dir, set_code, key, message
):
    directory = cards_dir / "src/printings"
    with (directory / f"{set_code}.tsv").open("a") as shard:
        shard.write(f"{key}\t{identity(1)}\t-\t-\n")
    with pytest.raises(ValueError, match=message):
        read_printings(directory)


def test_rust_strings_count_helper_literals_and_ignore_comments():
    fixture = coverage.ROOT / "managym/cards/tests/fixtures/rust_literals"
    source = fixture.with_suffix(".txt").read_text(encoding="utf-8")
    expected = json.loads(fixture.with_suffix(".json").read_text(encoding="utf-8"))
    assert coverage.rust_strings(source) == set(expected)


def test_catalog_requires_unique_oracle_joins():
    inventory = coverage_records.ReleaseInventory(
        names={identity(1): "Left // Shared", identity(2): "Right // Shared"},
    )
    first = {"key": "one.left", "registry_name": "Left", "scryfall_id": None}
    catalog = coverage.Catalog([first, {**first, "key": "two.left"}], {})
    with pytest.raises(ValueError, match="two.left"):
        catalog.join((), inventory)
    catalog = coverage.Catalog([{**first, "registry_name": "Shared"}], {})
    with pytest.raises(ValueError, match="one.left"):
        catalog.join((), inventory)


@pytest.mark.parametrize(
    "body",
    [
        "invalid\t1\tBogus\n",
        f"{identity(1)}\t1\tName\n{identity(1)}\t1\tOther\n",
        f"{identity(1)}\t0\tBogus\n",
        f"{identity(1)}\t1\tZebra\n{identity(2)}\t1\tAntelope\n",
    ],
)
def test_invalid_members_fail_validation(tmp_path, body):
    path = tmp_path / "bad.tsv"
    path.write_text("oracle_id\tcopies\tname\n" + body)
    with pytest.raises(ValueError, match="bad.tsv"):
        coverage_records.read_members(path)


def test_malformed_review_line_names_its_location(tmp_path):
    path = tmp_path / "review.jsonl"
    path.write_text(
        json.dumps({"oracle_id": identity(1), "cohort": "objects"})
        + '\n{"oracle_id": "00\n'
    )
    with pytest.raises(ValueError, match=r"review\.jsonl:2: "):
        coverage_records.read_review(path)


def test_committed_coverage_records_validate():
    records = coverage_records.read_records(coverage.RECORDS)
    order = [target.slug for target in records.targets if not target.host]
    assert order[0] == "vow"
    assert order[-1] == "arena"
    slugs = [target.slug for target in records.targets]
    collated = limited_sheets.collation_cards()
    assert {sheet.host for sheet in limited_sheets.SHEETS}.isdisjoint(collated)
    for host in (*collated, "ecl", "eoe", "dft", "tdm"):
        assert slugs[slugs.index(host) + 1] == f"{host}-boosters"
    for host, cards in collated.items():
        assert [t.slug for t in records.targets if t.host == host] == [
            f"{host}-boosters"
        ]
        assert records.members[f"{host}-boosters"].keys() == cards.keys()
    assert "Ragnarok, Divine Deliverance" in records.members["fin"].values()
    assert (
        "Ragnarok, Divine Deliverance" not in records.members["fin-boosters"].values()
    )
    assert "arena" not in records.members
    assert records.review


def test_first_owner_reproduces_december_cube_metrics():
    wave = coverage.RECORDS
    frozen = wave / "research/coverage-2026-12/cubes"
    cubes = ("elemental", "crucible", "gaelaria")
    rows_by_cube = {
        slug: [
            json.loads(line)
            for line in (frozen / f"{slug}.jsonl").read_text().splitlines()
        ]
        for slug in cubes
    }
    all_rows = {row["oracle_id"]: row for rows in rows_by_cube.values() for row in rows}
    standard_order = "fdn tla fra hob msh sos spm tmt ecl trk eoe dft fin tdm".split()
    memberships = {
        code: {
            oid for oid, row in all_rows.items() if code.upper() in row["stage1_sets"]
        }
        for code in standard_order
    }
    memberships.update(
        {
            slug: {row["oracle_id"] for row in rows}
            for slug, rows in rows_by_cube.items()
        }
    )
    owners = coverage.first_owners(
        memberships.items(),
        (oid for oid, row in all_rows.items() if row["definition"]),
    )
    for oid, row in all_rows.items():
        owner = owners[oid]
        expected = "standard" if owner in standard_order else owner
        assert expected == row["coverage_owner"]

    counts = Counter(owners.values())
    assert [len(memberships[slug]) for slug in cubes] == [401, 250, 511]
    assert [counts[slug] for slug in cubes] == [164, 213, 326]
    assert sum(counts[code] for code in standard_order) == 131
    assert sum(counts[slug] for slug in cubes) == 703
    assert [
        len(memberships[left] & memberships[right])
        for left, right in combinations(cubes, 2)
    ] == [13, 52, 54]
    assert sum(row["tier"] == "single-mechanic" for row in all_rows.values()) == 21
    # The historical fixture starts at Standard. Current ownership puts VOW first.
    assert coverage.first_owners(
        {
            "vow": {"a"},
            "fdn": {"a", "b", "c"},
            "elemental": {"a", "b", "d"},
        }.items(),
        {"c"},
    ) == {"a": "vow", "b": "fdn", "c": "main", "d": "elemental"}


def test_refresh_printings_resolve_bulk_downloads_caches_and_reuses(
    tmp_path, monkeypatch
):
    cache = tmp_path / "scryfall/default-cards.jsonl.gz"
    explicit = tmp_path / "explicit.jsonl.gz"
    assert refresh_printings.resolve_bulk(explicit, cache=cache) == explicit

    downloads: list[str] = []

    def fake_check_output(cmd):
        assert cmd[-1] == refresh_printings.DEFAULT_BULK_URL
        return json.dumps(
            {"jsonl_download_uri": "https://example.invalid/dc.jsonl.gz"}
        ).encode()

    def fake_run(cmd, *, check):
        assert check is True
        downloads.append(cmd[cmd.index("-o") - 1])
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"gz-payload")

    monkeypatch.setattr(refresh_printings.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(refresh_printings.subprocess, "run", fake_run)

    assert refresh_printings.resolve_bulk(None, cache=cache) == cache
    assert cache.read_bytes() == b"gz-payload"
    assert downloads == ["https://example.invalid/dc.jsonl.gz"]
    assert list(cache.parent.glob("*.tmp")) == []

    # Cached file is reused without a second download unless refresh_cache=True.
    assert refresh_printings.resolve_bulk(None, cache=cache) == cache
    assert len(downloads) == 1
    assert (
        refresh_printings.resolve_bulk(None, refresh_cache=True, cache=cache) == cache
    )
    assert len(downloads) == 2
