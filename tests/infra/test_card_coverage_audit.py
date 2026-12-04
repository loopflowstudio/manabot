from collections import Counter
import gzip
from itertools import combinations
import json
from uuid import UUID

import pytest

from scripts.cards import coverage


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


def test_report_and_refresh_join_release_scopes(tmp_path, capsys):
    wave = tmp_path / "wave"
    wave.mkdir()
    (wave / "targets.tsv").write_text(
        "list\tkind\thost\tlabel\n"
        "fra\tstandard\t\tReality Fracture\nfin\tstandard\t\tFinal Fantasy\n"
        "example\tcube\t\tExample\narena\tarena\t\tPaper Arena\n"
    )
    (wave / "review.jsonl").write_text(
        json.dumps({"oracle_id": identity(1), "defects": ["MTG-42"]})
        + "\n"
        + json.dumps(
            {"oracle_id": identity(3), "cohort": "costs", "obligation": "Pay X"}
        )
        + "\n"
    )
    earlier, final, fracture = "2024-01-01", "2025-06-13", "2026-10-02"
    legal = {"legalities": {"standard": "legal"}}
    main = printing(11, 1, "Hero // Mask", "fin", final, booster=True, **legal)
    main["card_faces"] = [{"name": "Hero"}, {"name": "Mask"}]
    bulk = tmp_path / "cards.jsonl.gz"
    with gzip.open(bulk, "wt") as target:
        for row in (
            main,
            printing(21, 1, "Hero // Mask", "fin", final, booster=True, **legal),
            printing(12, 2, "Relic", "fca", final),
            printing(13, 2, "Relic", "old", earlier),
            printing(14, 3, "Future Duel", "fra", fracture, **legal),
            printing(15, 4, "Guest", "spg", fracture),
            printing(16, 4, "Guest", "old", earlier, games=["paper", "arena"]),
            printing(17, 5, "Another Guest", "spg", "2026-04-24"),
            printing(18, 6, "Companion", "fic", final, **legal),
            printing(19, 7, "Unreleased", "fra", "2027-02-01", **legal),
            printing(22, 9, "Cube Card", "old", earlier),
            printing(
                20, 8, "Mountain", "fin", final, type_line="Basic Land", booster=True
            ),
        ):
            target.write(json.dumps(row) + "\n")

    inventory = coverage.ReleaseInventory.load(bulk, fracture, {identity(15)})
    cube = tmp_path / "cube.txt"
    cube.write_text("Hero\nHero // Mask\nRelic\nCube Card\n")
    coverage.refresh(wave, inventory, [f"example={cube}"])
    records = coverage.read_records(wave)
    assert records.members["fra"] == {identity(3): "Future Duel"}
    assert records.members["fra-spg"] == {identity(4): "Guest"}
    assert records.members["fin-fca"] == {identity(2): "Relic"}
    assert (wave / "targets/example.tsv").read_text().splitlines()[2].split("\t") == [
        identity(1),
        "2",
        "Hero // Mask",
    ]
    before = (wave / "targets/example.tsv").read_bytes()
    coverage.refresh(wave, inventory, [])
    assert (wave / "targets/example.tsv").read_bytes() == before
    assert not (wave / "targets/arena.tsv").exists()

    cards_dir = tmp_path / "cards"
    tests = cards_dir / "tests/cards"
    tests.mkdir(parents=True)
    (tests / "fin.rs").write_text('/// "Guest" docs only\nassert_card(r#"Hero"#);')
    (tests / "old.rs").write_text('helper("Guest");')
    src = cards_dir / "src"
    src.mkdir()
    (src / "boosters.tsv").write_text("fin.hero\tfin\n")
    catalog = coverage.Catalog(
        [
            {"key": "fin.hero", "registry_name": "Hero", "scryfall_id": None},
            {"key": "old.guest", "registry_name": "Guest", "scryfall_id": identity(15)},
        ],
        {"fin": {"fin.hero"}, "fra": set()},
    )
    coverage.report(records, catalog, inventory, [], False, None, cards_dir)
    result = capsys.readouterr().out
    assert "| Standard | fin | 1 | 1 | 0 | 1 | 1 | 0 | 0 |" in result
    assert "| Limited (main) | fin | 1 | 1 | 0 | 1 | 1 | 0 | 0 |" in result
    assert "| Limited (main) | fra | 1 (booster_flags_unpopulated)" in result
    assert (
        "| Limited (Special Guests) | fra-spg | 1 | 0 | 1 | 1 | 0 | 1 | 0 |" in result
    )
    assert "| Limited (bonus sheet) | fin-fca | 1 | 0 | 1 | 0 | 0 | 0 | 1 |" in result
    assert "| fin | fic | 1 | 1 | 1 | 1 |" in result
    assert "| Stage 2 | example | 3 | 1 |" in result
    assert "| old | 1 | 1 | 0 | 0 | 0 |" in result
    assert "open_defect: Hero — MTG-42" in result
    assert "missing_booster_index: fra-spg — old.guest" in result

    coverage.report(records, catalog, inventory, ["fin"], False, set(), cards_dir)
    result = capsys.readouterr().out
    assert "| Standard | fin | 1 | 1 | 0 | 1 | 1 | 1 | 0 |" in result
    assert "stale_defect: Hero — MTG-42" in result

    coverage.report(records, catalog, None, ["fra"], True, None, cards_dir)
    assert (
        f"| Future Duel | fra | costs | — | — | Pay X | — | {identity(3)} |"
        in capsys.readouterr().out
    )

    coverage.report(records, catalog, None, ["fin"], True, None, cards_dir)
    result = capsys.readouterr().out
    assert f"| Relic | fin-fca | — | — | — | — | — | {identity(2)} |" in result
    assert "Hero // Mask" not in result

    coverage.report(
        records,
        catalog,
        inventory,
        ["arena"],
        False,
        set(),
        cards_dir,
        list_members=True,
    )
    assert (
        f"| Guest | {identity(4)} | main | old.guest | yes | yes |"
        in capsys.readouterr().out
    )


def test_rust_strings_count_helper_literals_and_ignore_comments():
    source = r"""
        // "Only on a line"
        /// "Only in docs"
        /* "Outer" /* "Nested" */ "Still in a comment" */
        let quote = '"';
        helper("Spinner of Souls", "Part in Friendship");
        helper(r##"Keep /* these */ and "quotes""##, "Card\u{27}s name");
    """
    assert coverage.rust_strings(source) == {
        "Spinner of Souls",
        "Part in Friendship",
        'Keep /* these */ and "quotes"',
        "Card's name",
    }


def test_catalog_requires_unique_oracle_joins():
    inventory = coverage.ReleaseInventory(
        names={identity(1): "Left // Shared", identity(2): "Right // Shared"},
    )
    first = {"key": "one.left", "registry_name": "Left", "scryfall_id": None}
    catalog = coverage.Catalog([first, {**first, "key": "two.left"}], {})
    with pytest.raises(ValueError, match="two.left"):
        catalog.join({}, inventory)
    catalog = coverage.Catalog([{**first, "registry_name": "Shared"}], {})
    with pytest.raises(ValueError, match="one.left"):
        catalog.join({}, inventory)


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
        coverage.read_members(path)


def test_committed_coverage_records_validate():
    records = coverage.read_records(coverage.WAVE)
    assert records.targets[0].slug == "vow"
    assert records.targets[-1].slug == "arena"
    assert "arena" not in records.members
    assert len(records.members["fra-spg"]) == 10
    assert len(records.members["fin-fca"]) == 64
    assert records.review


def test_first_owner_reproduces_december_cube_metrics():
    wave = coverage.WAVE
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
        [*standard_order, *cubes],
        memberships,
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
        ["vow", "fdn", "elemental"],
        {
            "vow": {"a"},
            "fdn": {"a", "b", "c"},
            "elemental": {"a", "b", "d"},
        },
        {"c"},
    ) == {"a": "vow", "b": "fdn", "c": "main", "d": "elemental"}
