import gzip
import hashlib
import json

import pytest

from scripts import rulings_census as census


@pytest.fixture
def inventory(tmp_path):
    def write(path, content):
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
        return destination

    ids = {key: f"00000000-0000-0000-0000-{key:0>12}" for key in "abcd"}
    write(
        census.PRINTINGS / "abc.tsv",
        f"abc.island\t{ids['b']}\t-\t-\n"
        f"abc.bolt\t{ids['a']}\t-\t-\n"
        f"abc.new_mechanic\t{ids['c']}\t-\t-\n",
    )
    write(census.PRINTINGS / "xyz.tsv", f"xyz.other\t{ids['d']}\tabc\t-\n")
    write(census.LEDGER / "abc.jsonl", "")
    write(census.LEDGER / "abc.none.txt", "abc.island\nabc.new_mechanic\n")
    bulk = tmp_path / "rulings.jsonl.gz"
    with gzip.open(bulk, "wt", encoding="utf-8") as file:
        for oracle, when, text, source in [
            ("a", "2022-01-02", "It’s  a spell.", "wotc"),
            ("a", "2021-01-02", "It's a spell.", "wotc"),
            ("a", "2021-01-02", "It's a spell.", "wotc"),
            ("b", "2021-01-02", "Editorial note.", "scryfall"),
            ("d", "2023-01-02", "It's a spell.", "wotc"),
        ]:
            file.write(
                json.dumps(
                    {
                        "oracle_id": ids[oracle],
                        "published_at": when,
                        "comment": text,
                        "source": source,
                    }
                )
                + "\n"
            )

    digest = hashlib.sha256(b"It's a spell.").hexdigest()[:12]
    bolt = {
        "card": "abc.bolt",
        "published_at": "2021-01-02",
        "ruling_hash": digest,
        "summary": "The object is a spell.",
        "status": "tested",
        "test": "cards::abc::is_a_spell",
    }
    other = dict(bolt, card="xyz.other", published_at="2023-01-02")

    def write_ledger(*rows):
        for code in ("abc", "xyz"):
            write(
                census.LEDGER / f"{code}.jsonl",
                "".join(
                    json.dumps(row) + "\n"
                    for row in rows
                    if row["card"].startswith(f"{code}.")
                ),
            )

    def check(*sets, dump=False):
        return census.check(tmp_path, bulk, sets, dump, "fixture")

    write(
        "managym/cards/tests/cards/abc.rs",
        "#[test]\nfn is_a_spell() {}\n",
    )
    return write, write_ledger, check, bolt, other


@pytest.mark.parametrize("bug_id", ["MTG-123", "12ab34"])
def test_reprints_join_to_earliest_wotc_ruling_and_share_classification(
    inventory, capsys, bug_id
):
    write, write_ledger, check, bolt, other = inventory
    write(
        "managym/cards/tests/cards/abc.rs",
        f'#[test]\n#[ignore = "{bug_id}: known gap"]\nfn is_a_spell() {{}}\n',
    )
    write_ledger(bolt)
    assert not check("abc", dump=True)
    output = capsys.readouterr()
    assert json.loads(output.out) == {**other, "comment": "It's a spell."}
    assert "0 tested, 1 ignored" in output.err
    assert "missing rulings: 1" in output.err
    assert "missing zero-ruling cards: 0" in output.err

    write_ledger(bolt, other)
    assert check("abc")
    assert "4 cards: 2 with 2 rulings, 2 with none" in capsys.readouterr().out
    assert check("xyz")
    assert "1 cards: 1 with 1 rulings, 0 with none" in capsys.readouterr().out


def test_reports_date_drift_removed_rulings_and_stale_zero_list(inventory, capsys):
    write, write_ledger, check, bolt, other = inventory
    changed = dict(bolt, published_at="2022-01-02")
    removed = dict(bolt, ruling_hash="123456789abc")
    write_ledger(changed, removed, other)
    write(census.LEDGER / "abc.none.txt", "abc.bolt\nabc.island\n")
    assert not check()
    output = capsys.readouterr().out
    assert "expected published_at 2021-01-02" in output
    assert "abc.bolt 123456789abc: no such WotC ruling" in output
    assert "abc.bolt: listed as zero-ruling but has WotC rulings" in output
    assert "missing zero-ruling cards: 1\nabc.new_mechanic" in output


def test_checks_needs_against_full_catalog(inventory, capsys):
    _, write_ledger, check, bolt, other = inventory
    for row in (bolt, other):
        del row["test"]
        row.update(status="needs", needs=["new-mechanic"])
    write_ledger(bolt, other)
    assert not check("xyz")
    assert "needs new-mechanic, now a catalog card" in capsys.readouterr().out


def test_rejects_broken_ledger_at_the_line(inventory):
    write, write_ledger, check, bolt, other = inventory
    write_ledger(bolt, dict(bolt, published_at="2022-01-02"))
    with pytest.raises(ValueError, match=r"abc\.jsonl:2: duplicate ruling"):
        check()

    write_ledger(bolt, dict(other, summary="A different claim."))
    with pytest.raises(ValueError, match=r"xyz\.jsonl:1: inconsistent classification"):
        check()

    write(census.LEDGER / "abc.jsonl", "{broken}\n")
    with pytest.raises(ValueError, match=r"abc\.jsonl:1:"):
        check()


def test_rejects_malformed_upstream(inventory):
    write, _, check, _, _ = inventory
    bulk = write(
        "rulings.jsonl", '{"oracle_id":"a","source":"wotc","published_at":"2021-02-30"}'
    )
    with pytest.raises(ValueError, match=r"rulings.jsonl:1: invalid ruling"):
        census.rulings(bulk, {"a": "abc.bolt"})
    with pytest.raises(ValueError, match="no built cards in scope"):
        check("unknown")


def test_zero_ruling_shard_allows_unsorted_rows_and_rejects_duplicates(inventory):
    write, write_ledger, check, bolt, other = inventory
    write_ledger(bolt, other)
    path = census.LEDGER / "abc.none.txt"
    rows = "abc.new_mechanic\nabc.island\n"
    write(path, rows)
    assert check()
    write(path, rows + "abc.new_mechanic\n")
    with pytest.raises(
        ValueError, match=r"abc\.none\.txt:3: duplicate zero-ruling card"
    ):
        check()
