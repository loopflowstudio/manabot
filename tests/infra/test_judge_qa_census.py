import json
import sys
from urllib.error import URLError

import pytest

from scripts import judge_qa_census as census


def article(body):
    return f'<i>Published on 11/18/2024</i><h1 class="articleTitle">A column</h1>{body}<a name="comments">'


def anchor(n):
    return f'<span class="artanchor" id="q{n}"><b>Q:</b></span>'


def test_quiz_options_use_question_cards_but_not_answer_analogies():
    column = census.Column(4324, "2024-11-18", "Quiz")
    source = article(
        anchor(1)
        + """
        <a href="/Card?name=Pyroclasm" class="autocard">the sweeper</a> resolves.
        <b>A:</b> The answer is...
        <blockquote>A: <a class="autocard" href="/Card/42"><i>Plains</i></a>.</blockquote>
        <b>The answer is</b> CR 608.2c and 608.2c.
        <a class="autocard" href="/Card?name=Other+Spell">Other Spell</a> is analogous.
        <hr>
        """
    )
    (question,) = census.questions(column, source)
    assert question.url == f"{column.url}#q1"
    assert question.cards == ("Pyroclasm", "Plains")
    assert question.cites == ("608.2c",)
    assert census.in_scope(question, {"pyroclasm": "pyroclasm"}, set())


def test_topsy_turvy_pairs_each_question_with_its_preceding_answer():
    source = article(
        "<b>A:</b> Rule 101.2."
        + anchor(1)
        + "Does this work?<hr><b>A:</b> Rule 608.2c."
        + anchor(2)
        + "What resolves?<hr>"
    )
    questions = census.questions(
        census.Column(3459, "2024-11-18", "Topsy Turvy"), source
    )
    assert [question.cites for question in questions] == [("101.2",), ("608.2c",)]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (anchor(1) + "What resolves?", r"#q1: missing answer marker"),
        (anchor(2) + "<b>A:</b> No.", r"#q2: expected anchor q1"),
        ("A truncated column", r"no question anchors"),
    ],
)
def test_invalid_question_markup_identifies_its_source(body, message):
    column = census.Column(4318, "2024-11-18", "A column")
    with pytest.raises(ValueError, match=message):
        census.questions(column, article(body))


def test_closed_set_scope_resolves_back_faces_and_ignores_true_basics():
    column = census.Column(4400, "2024-11-18", "A column")
    faces = {"frontface": "frontface", "backface": "frontface"}
    assert census.in_scope(
        census.Question(
            column, "q1", ("Back Face", "Snow-Covered Island", "Wastes"), ()
        ),
        faces,
        {"frontface"},
    )
    assert not census.in_scope(
        census.Question(column, "q2", ("Back Face", "Unbuilt Card"), ()),
        faces,
        {"frontface"},
    )


@pytest.fixture
def census_checkout(tmp_path, monkeypatch):
    archive = tmp_path / "cranial_insertion"
    archive.mkdir()
    ledger = tmp_path / "judge_qa.jsonl"
    monkeypatch.setattr(census, "CACHE", tmp_path)
    monkeypatch.setattr(census, "ARCHIVE", archive)
    monkeypatch.setattr(census, "ROOT", tmp_path)
    monkeypatch.setattr(census, "LEDGER", ledger)
    monkeypatch.setattr(census, "ISSUES", {2024: 1})
    monkeypatch.setattr(census, "catalog_faces", lambda root: {"newspell": "newspell"})
    monkeypatch.setattr(census, "closed_cards", lambda: set())
    monkeypatch.setattr(sys, "argv", ["judge_qa_census.py", "check"])

    (archive / "archive_2024.html").write_text(
        """
        <div class="excerpt-category">11/18/2024</div>
        <h2><a href="/article/4318">A column</a></h2>
        <a href="article/4319">Deutsch</a>
        """,
        encoding="utf-8",
    )
    (tmp_path / "MagicCompRules_20261106.txt").write_text(
        "These rules are effective as of November 6, 2026.\n"
        "608.2c Fictional rule description.\n",
        encoding="utf-8",
    )
    return archive / "article_4318.html", ledger


def test_check_covers_every_question_and_rejects_drift(
    census_checkout, tmp_path, capsys
):
    column, ledger = census_checkout
    column.write_text(
        article(anchor(1) + "What did it do? <b>A:</b> CR 608.2c."),
        encoding="utf-8",
    )
    ledger.touch()
    assert census.main() == 1
    assert "missing ledger rows: 1" in capsys.readouterr().out

    source = tmp_path / "managym/tests/rules/witnesses.rs"
    source.parent.mkdir(parents=True)
    source.write_text(
        '#[test]\n#[ignore = "a0123f: engine divergence"]\nfn example() {}\n',
        encoding="utf-8",
    )
    row = {
        "url": f"{census.SITE}/article/4318#q1",
        "date": "2024-11-18",
        "rule": "608.2c",
        "status": "tested",
        "test": "rules::witnesses::example",
        "cites": ["608.2c"],
        "superseded": "The wording changed.",
    }

    def write(*rows):
        ledger.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    write(row)
    assert census.main() == 0
    result = capsys.readouterr().out
    assert "missing ledger rows: 0" in result
    assert "stale ledger rows: 0" in result
    assert "superseded 1, disagreement 0, ignored divergences 1" in result
    assert "rules::witnesses::example: a0123f: engine divergence" in result

    write(row, dict(row, url=row["url"].replace("#q1", "#q2")))
    assert census.main() == 1
    assert "no such question anchor" in capsys.readouterr().out

    write(dict(row, status="needs", needs=["new-spell"], rule="608.2z"))
    assert census.main() == 1
    result = capsys.readouterr().out
    assert "needs new-spell, now a catalog card" in result
    assert "not a current CR subrule: 608.2z" in result

    write(row, row)
    assert census.main() == 1
    assert "duplicate ledger URL" in capsys.readouterr().err


def test_partial_cache_fails_and_fetch_resumes_after_error(
    census_checkout, monkeypatch, capsys
):
    column, _ = census_checkout
    assert census.main() == 1
    assert f"incomplete cache ({column}); run fetch" in capsys.readouterr().err

    requested = []

    def unavailable(request, *, timeout):
        requested.append(request.full_url)
        raise URLError("archive unavailable")

    monkeypatch.setattr(census, "urlopen", unavailable)
    with pytest.raises(OSError, match="archive unavailable"):
        census.fetch(0)
    assert requested == [f"{census.SITE}/article/4318"]
    assert not column.exists()

    column.write_text(
        article(anchor(1) + "Question? <b>A:</b> Answer."), encoding="utf-8"
    )
    census.fetch(0)
    assert requested == [f"{census.SITE}/article/4318"]
