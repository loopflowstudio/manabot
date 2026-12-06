from dataclasses import replace
import json

import pytest

from scripts import external_census


def test_java_census_counts_annotated_methods_and_ignores_comments():
    source = """
    class TestSource {
        // @Test public void commentedOut() {}
        /* @Test public void commentedBlock() {} */
        @Test(timeOut = 60000)
        @Ignore("upstream regression")
        public void disabledStillNeedsTriage() {}

        @org.junit.Test
        void ordinaryTest() {
            final String example = "@Test";
        }
    }
    """
    assert external_census.java_tests(source, "TestSource.java") == [
        "disabledStillNeedsTriage",
        "ordinaryTest",
    ]


def test_census_requires_a_row_for_each_method_at_the_pins(
    tmp_path, monkeypatch, capsys
):
    def write(path, contents):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    def pin(upstream, suites, files):
        repo = tmp_path / f"{upstream.engine}-source"
        for file, text in files.items():
            write(repo / upstream.directory / file, text)
        git = external_census.git
        git(repo, "init", "-q")
        git(repo, "add", ".")
        git(
            repo,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Test fixtures",
        )
        return replace(
            upstream,
            url=repo.as_uri(),
            pin=git(repo, "rev-parse", "HEAD"),
            suites=suites,
        )

    cards = tmp_path / external_census.CARD_ROOT
    write(cards / "src/lib.rs", "    managym_cards_a_c::cards,\n")
    write(
        cards / "sets/a_c/src/lib.rs",
        '#[path = "../../../src/abc.rs"]\nmod abc;\n    abc::cards(),\n',
    )
    write(
        cards / "src/abc.rs",
        """fn front_face() -> CardDefinition {
    CardDefinition {
        key: "abc.front_face",
        scryfall_id: "a6daac36-775a-4537-817d-ca093af88335",
        printed: PrintedCharacteristics {
            name: "Front Face".into(),
            inset: Some(InsetSpell::Prepared(PrintedCharacteristics {
                name: "Other Spell".into(),
            })),
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Reverse Face".into(),
        })),
    }
}
""",
    )
    assert external_census.catalog_faces(tmp_path) == {
        "frontface": "abc.front_face",
        "reverseface": "abc.front_face",
    }
    forge_file = "game/RuleTest.java"
    xmage_file = "cards/ReverseFaceTest.java"
    xmage = pin(
        external_census.XMAGE,
        (),
        {
            xmage_file: "@Test public void checksBackFace() {}",
            "cards/OtherSpellTest.java": "@Test public void checksCompanionSpell() {}",
        },
    )
    forge = pin(
        external_census.FORGE,
        (forge_file,),
        {forge_file: "@Test public void checksRule() {}"},
    )
    monkeypatch.setattr(external_census, "XMAGE", xmage)
    monkeypatch.setattr(external_census, "FORGE", forge)
    ledger = tmp_path / external_census.LEDGER
    write(ledger, "")

    assert not external_census.check(tmp_path)
    output = capsys.readouterr().out
    assert "catalog: 1 non-basic cards" in output
    assert "whole-file scope: 2 files, 2 tests" in output
    assert "missing ledger rows: 2" in output
    assert "checksBackFace" in output
    assert "checksRule" in output
    assert "checksCompanionSpell" not in output

    for upstream, file, method, status in [
        (xmage, xmage_file, "checksBackFace", "needs"),
        (forge, forge_file, "checksRule", "out-of-scope"),
    ]:
        with ledger.open("a") as entries:
            entries.write(
                json.dumps(
                    {
                        "engine": upstream.engine,
                        "source_file": f"{upstream.directory}/{file}",
                        "source_test": method,
                        "status": status,
                    }
                )
                + "\n"
            )
    assert external_census.check(tmp_path)
    output = capsys.readouterr().out
    assert "missing ledger rows: 0" in output
    assert "stale ledger rows: 0" in output

    rows = ledger.read_text()
    for row in [
        {
            "engine": "xmage",
            "source_file": f"{xmage.directory}/cards/OtherSpellTest.java",
            "source_test": "checksCompanionSpell",
            "status": "needs",
            "needs": ["reverse-face"],
        },
        {
            "engine": "forge",
            "source_file": f"{forge.directory}/{forge_file}",
            "source_test": "renamedUpstream",
            "status": "tested",
        },
    ]:
        with ledger.open("a") as entries:
            entries.write(json.dumps(row) + "\n")
    assert not external_census.check(tmp_path)
    output = capsys.readouterr().out
    assert "stale ledger rows: 2" in output
    assert "needs reverse-face, now a catalog card" in output
    assert "renamedUpstream: no such test at the pin" in output
    ledger.write_text(rows)

    with ledger.open("a") as entries:
        entries.write('{"engine":\n')
    with pytest.raises(ValueError, match=r"external_scenarios\.jsonl:3: "):
        external_census.check(tmp_path)
