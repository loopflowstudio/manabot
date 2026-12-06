"""Audit the closed-catalog Cranial Insertion questions against the judge Q&A ledger."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from html import unescape
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

if __package__:
    from .external_census import BASICS, CARD_KEY, CARD_ROOT, catalog_faces, name_key
else:
    from external_census import BASICS, CARD_KEY, CARD_ROOT, catalog_faces, name_key

SITE = "https://www.cranial-insertion.com"
CR = "https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/judge_qa"
ARCHIVE = CACHE / "cranial_insertion"
LEDGER = ROOT / "managym/tests/fixtures/judge_qa.jsonl"
SINCE = "2021-01-01"
SETS = ("fdn", "tla", "fra", "hob")
BASIC_NAMES = BASICS | {f"snowcovered{name}" for name in BASICS} | {"wastes"}
FOUNDATIONS_COLUMNS = (4314, 4318)
WHOLE_COLUMNS = (
    3468,
    3548,
    3624,
    3686,
    3742,
    3814,
    3870,
    3912,
    4052,
    4157,
    4249,
    4302,
    4324,
)
# The 2025 season ended with the hiatus on July 14.
ISSUES = {2021: 52, 2022: 52, 2023: 52, 2024: 52, 2025: 28}
ARCHIVE_ROW = re.compile(
    r'<div class="excerpt-category">\s*(\d\d/\d\d/\d{4})\s*</div>'
    r'.*?<h2><a href="/article/([1-9][0-9]*)">(.*?)</h2>',
    re.S,
)


@dataclass(frozen=True)
class Column:
    id: int
    date: str
    title: str

    @property
    def url(self) -> str:
        return f"{SITE}/article/{self.id}"


def archive_columns(source: str, year: int) -> list[Column]:
    columns = [
        Column(
            int(id_),
            datetime.strptime(date, "%m/%d/%Y").date().isoformat(),
            unescape(re.sub(r"<[^>]+>", "", title)).strip(),
        )
        for date, id_, title in ARCHIVE_ROW.findall(source)
    ]
    if (
        len(columns) != ISSUES[year]
        or len({column.id for column in columns}) != len(columns)
        or any(not column.date.startswith(f"{year}-") for column in columns)
    ):
        raise ValueError(f"archive {year}: expected {ISSUES[year]} English columns")
    return columns


def archive_path(year: int) -> Path:
    return ARCHIVE / ("archive.html" if year == 2025 else f"archive_{year}.html")


def fetch(delay: float) -> None:
    last_request = None

    def cache(url: str, path: Path) -> str:
        nonlocal last_request
        if path.is_file():
            return path.read_text(encoding="utf-8")
        if last_request is not None:
            time.sleep(max(0, delay - (time.monotonic() - last_request)))
        last_request = time.monotonic()
        request = Request(
            url, headers={"User-Agent": "Mozilla/5.0 (compatible; mtg-rules-study/1.0)"}
        )
        try:
            with urlopen(request, timeout=30) as response:
                content = response.read()
        except OSError as error:
            raise OSError(f"{url}: {error}") from error
        source = content.decode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
            temporary = Path(pending.name)
            try:
                pending.write(content)
                pending.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return source

    cache(CR, CACHE / "MagicCompRules_20261106.txt")
    count = 0
    for year in ISSUES:
        path = archive_path(year)
        columns = archive_columns(cache(f"{SITE}/archive?year={year}", path), year)
        for column in columns:
            cache(column.url, ARCHIVE / f"article_{column.id}.html")
        count += len(columns)
        print(f"cached {year}: {len(columns)} columns", flush=True)
    print(f"cached {count} English columns and the 2026-11-06 Comprehensive Rules")


ANCHOR = re.compile(r'<span\b[^>]*\sid=["\'](q[1-9][0-9]*)["\'][^>]*>', re.I)
ANSWER = re.compile(
    r"<(?:b|strong)\b[^>]*>\s*(?:A\s*:|The answer is)\s*</(?:b|strong)>", re.I
)
NUMBERED_HEADING = re.compile(r"<b>Question #[0-9]+:</b>", re.I)
SEPARATOR = re.compile(r"<hr\b[^>]*>", re.I)
QUIZ_CHOICES = re.compile(r"<blockquote\b[^>]*>(.*?)</blockquote>", re.I | re.S)
RULE = r"[1-9][0-9]{2}\.[1-9][0-9]*[a-z]?"
CITE = re.compile(rf"(?<![\w.]){RULE}(?!\w|\.\d)")
CR_ENTRY = re.compile(rf"^({RULE})(?:\. | )", re.M)
STATUSES = {"tested": "tested", "needs": "blocked", "out-of-scope": "out-of-scope"}


class Fragment(HTMLParser):
    """Read linked card identities and plain text, ignoring all HTML attributes but links."""

    def __init__(self, source: str) -> None:
        super().__init__()
        self.text: list[str] = []
        self.cards: list[str] = []
        self.link: str | None = None
        self.label: list[str] = []
        self.feed(source)
        self.close()
        if self.link is not None:
            raise ValueError("unclosed autocard link")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"p", "div", "br", "li", "blockquote"}:
            self.text.append(" ")
        props = dict(attrs)
        if tag == "a" and "autocard" in (props.get("class") or "").split():
            self.link = props.get("href") or ""
            self.label = []

    def handle_data(self, data: str) -> None:
        self.text.append(data)
        if self.link is not None:
            self.label.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.link is not None:
            query = parse_qs(urlsplit(self.link).query)
            name = query.get("name", ["".join(self.label)])[0].strip()
            if not name:
                raise ValueError("autocard link has neither a name nor a label")
            self.cards.append(name)
            self.link = None


@dataclass(frozen=True)
class Question:
    column: Column
    anchor: str | None
    cards: tuple[str, ...]
    cites: tuple[str, ...]

    @property
    def url(self) -> str:
        if self.anchor is None:
            raise ValueError(f"{self.column.url}: in-scope question has no permalink")
        return f"{self.column.url}#{self.anchor}"


def questions(column: Column, source: str) -> list[Question]:
    intro, marker, body = source.partition('class="articleTitle"')
    date = datetime.fromisoformat(column.date).strftime("%m/%d/%Y")
    if (
        not marker
        or f"Published on {date}" not in intro
        or 'name="comments"' not in body
    ):
        raise ValueError(f"{column.url}: expected the dated article body")
    body = body.split('name="comments"', 1)[0]
    parts = ANCHOR.split(body)
    blocks: list[tuple[str | None, str]] = list(
        zip(parts[1::2], parts[2::2], strict=True)
    )
    if not blocks:
        numbered = NUMBERED_HEADING.split(body)
        if column.id != 4142 or len(numbered) != 21:
            raise ValueError(f"{column.url}: no question anchors")
        # These 20 questions have visible numbers, but no linkable anchors.
        blocks = [(None, block) for block in numbered[1:]]
    result = []
    previous = parts[0]
    for ordinal, (anchor, block) in enumerate(blocks, 1):
        try:
            if anchor is not None and anchor != f"q{ordinal}":
                raise ValueError(f"expected anchor q{ordinal}")
            # Topsy Turvy deliberately prints every answer before its question.
            if column.id == 3459:
                prompt = SEPARATOR.split(block, maxsplit=1)[0]
                markers = list(ANSWER.finditer(previous))
                answer = previous[markers[-1].end() :] if markers else ""
            elif marker := ANSWER.search(block):
                prompt = block[: marker.start()]
                answer = SEPARATOR.split(block[marker.end() :], maxsplit=1)[0]
            else:
                raise ValueError("missing answer marker")
            if re.match(r"\s*The answer is\.{3}", answer, re.I):
                options = QUIZ_CHOICES.search(answer)
                if options is None:
                    raise ValueError("missing quiz answer choices")
                prompt += options[1]
                answer = answer[options.end() :]
            prompt, answer = Fragment(prompt), Fragment(answer)
            if not "".join(answer.text).strip():
                raise ValueError("empty answer")
            result.append(
                Question(
                    column,
                    anchor,
                    tuple(dict.fromkeys(prompt.cards)),
                    tuple(dict.fromkeys(CITE.findall("".join(answer.text)))),
                )
            )
        except ValueError as error:
            label = f"#{anchor}" if anchor else f" question {ordinal}"
            raise ValueError(f"{column.url}{label}: {error}") from error
        previous = block
    return result


def load_questions() -> tuple[list[Column], list[Question]]:
    columns = []
    scanned = []
    for year in ISSUES:
        path = archive_path(year)
        columns.extend(
            column
            for column in archive_columns(path.read_text(encoding="utf-8"), year)
            if column.date >= SINCE
        )
    ids = {column.id for column in columns}
    if len(ids) != len(columns):
        raise ValueError("duplicate column IDs across archive years")
    for column in columns:
        source = (ARCHIVE / f"article_{column.id}.html").read_text(encoding="utf-8")
        scanned.extend(questions(column, source))
    return columns, scanned


def in_scope(question: Question, faces: dict[str, str], closed: set[str]) -> bool:
    if question.column.id in FOUNDATIONS_COLUMNS:
        return True
    fronts = {
        faces.get(name_key(card))
        for card in question.cards
        if name_key(card) not in BASIC_NAMES
    }
    return None not in fronts and (
        question.column.id in WHOLE_COLUMNS or not fronts.isdisjoint(closed)
    )


def closed_cards() -> set[str]:
    return {
        name_key(match["name"])
        for card_set in SETS
        for match in CARD_KEY.finditer(
            (ROOT / CARD_ROOT / "src" / f"{card_set}.rs").read_text(encoding="utf-8")
        )
        if match["set"] == card_set
    }


def ignored_witnesses(rows: list[dict]) -> dict[str, str]:
    modules = {"rules": "tests/rules", "cards": "cards/tests/cards"}
    reasons: dict[str, str] = {}
    for row in rows:
        if row["status"] != "tested":
            continue
        path = row["test"]
        suite, module, function = path.split("::")
        if suite not in modules or not all(
            re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in (module, function)
        ):
            raise ValueError(f"invalid witness path {path}")
        if path not in reasons:
            source = (ROOT / "managym" / modules[suite] / f"{module}.rs").read_text(
                encoding="utf-8"
            )
            attributes = re.search(
                rf"^((?:#\[[^\n]+\]\s*\n)+)fn {function}\b", source, re.M
            )
            ignored = attributes and re.search(
                r'^#\[ignore\s*=\s*"(.+)"\]', attributes[1], re.M
            )
            reasons[path] = ignored[1] if ignored else ""
    return {path: reason for path, reason in reasons.items() if reason}


def check(
    columns: list[Column],
    scanned: list[Question],
    candidates: dict[str, Question],
    faces: dict[str, str],
    current_rules: set[str],
) -> bool:
    rows: dict[str, dict] = {}
    stale = []
    anchors = {question.url: question for question in scanned if question.anchor}
    for number, line in enumerate(LEDGER.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        url = row["url"]
        if url in rows:
            raise ValueError(f"{LEDGER}:{number}: duplicate ledger URL {url}")
        rows[url] = row
        if url not in anchors:
            stale.append(f"{url}: no such question anchor in the archive window")
        elif url not in candidates:
            stale.append(f"{url}: no longer belongs to the census")
        else:
            question = anchors[url]
            if row["date"] != question.column.date:
                stale.append(f"{url}: expected publication date {question.column.date}")
            if tuple(row.get("cites", ())) != question.cites:
                stale.append(f"{url}: expected answer citations {list(question.cites)}")
        if "rule" in row and row["rule"] not in current_rules:
            stale.append(f"{url}: not a current CR subrule: {row['rule']}")
        stale.extend(
            f"{url}: needs {slug}, now a catalog card"
            for slug in row.get("needs", ())
            if name_key(slug) in faces
        )

    missing = candidates.keys() - rows.keys()
    covered = [rows[url] for url in sorted(candidates.keys() & rows.keys())]
    statuses = Counter(row["status"] for row in covered)
    ignored = ignored_witnesses(covered)
    print(f"cache: {len(columns)} columns ({len(scanned)} questions) since {SINCE}")
    totals = ", ".join(
        f"{name} {statuses[status]}" for status, name in STATUSES.items()
    )
    print(f"in-scope mined: {len(candidates)} ({totals})")
    overlays = {
        key: Counter(row["status"] for row in covered if key in row)
        for key in ("superseded", "disagreement")
    }
    print(
        "overlays: "
        + ", ".join(f"{key} {sum(counts.values())}" for key, counts in overlays.items())
        + f", ignored divergences {len(ignored)}"
    )
    for key, counts in overlays.items():
        if counts:
            print(
                f"{key}: "
                + ", ".join(
                    f"{name} {counts[status]}" for status, name in STATUSES.items()
                )
            )
    for path, reason in sorted(ignored.items()):
        print(f"{path}: {reason}")
    print(f"missing ledger rows: {len(missing)}")
    for url in sorted(missing):
        print(url)
    print(f"stale ledger rows: {len(stale)}")
    for message in stale:
        print(message)
    return not missing and not stale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    downloader = commands.add_parser("fetch")
    downloader.add_argument("--delay", type=float, default=1.5)
    commands.add_parser("mine")
    commands.add_parser("check")
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            if not math.isfinite(args.delay) or args.delay < 0:
                parser.error("--delay must be finite and nonnegative")
            fetch(args.delay)
            return 0
        try:
            columns, scanned = load_questions()
            rules = (CACHE / "MagicCompRules_20261106.txt").read_text(
                encoding="utf-8-sig"
            )
        except FileNotFoundError as error:
            raise ValueError(
                f"incomplete cache ({error.filename}); run fetch"
            ) from error
        current_rules = set(CR_ENTRY.findall(rules))
        if (
            "These rules are effective as of November 6, 2026." not in rules
            or not current_rules
        ):
            raise ValueError(
                "cache does not contain the 2026-11-06 Comprehensive Rules; run fetch"
            )
        faces, closed = catalog_faces(ROOT), closed_cards()
        candidates = {
            question.url: question
            for question in scanned
            if in_scope(question, faces, closed)
        }
        if args.command == "mine":
            for question in candidates.values():
                print(
                    json.dumps(
                        {
                            "url": question.url,
                            "date": question.column.date,
                            "title": question.column.title,
                            "cards": question.cards,
                            "cites": question.cites,
                        },
                        ensure_ascii=False,
                    )
                )
            return 0
        return 0 if check(columns, scanned, candidates, faces, current_rules) else 1
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
