"""Audit the closed-catalog Cranial Insertion questions against the judge Q&A ledger."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime
import gzip
from html import unescape
from html.parser import HTMLParser
from http.client import IncompleteRead
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
import zlib

if __package__:
    from .external_census import BASICS, catalog_faces, name_key
else:
    from external_census import BASICS, catalog_faces, name_key

SITE = "https://www.cranial-insertion.com"
CR_EFFECTIVE_DATE = date(2026, 11, 6)
CR = (
    f"https://media.wizards.com/{CR_EFFECTIVE_DATE:%Y}/downloads/"
    f"MagicCompRules%20{CR_EFFECTIVE_DATE:%Y%m%d}.txt"
)
ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "managym/tests/fixtures/judge_qa_index.json"
LEDGER = ROOT / "managym/tests/fixtures/judge_qa.jsonl"
SINCE = "2021-01-01"
SETS = ("fdn", "tla", "fra", "hob")
BASIC_NAMES = BASICS | {f"snowcovered{name}" for name in BASICS} | {"wastes"}
FOUNDATIONS_COLUMNS = (4314, 4318)
QUIZ_COLUMNS = (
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
        or any(
            not column.title or not column.date.startswith(f"{year}-")
            for column in columns
        )
    ):
        raise ValueError(f"archive {year}: expected {ISSUES[year]} English columns")
    return columns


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


def parse_rules(source: str) -> set[str]:
    effective = (
        f"{CR_EFFECTIVE_DATE:%B} {CR_EFFECTIVE_DATE.day}, {CR_EFFECTIVE_DATE:%Y}"
    )
    rules = set(CR_ENTRY.findall(source))
    if f"These rules are effective as of {effective}." not in source or not rules:
        raise ValueError(f"expected the {CR_EFFECTIVE_DATE} Comprehensive Rules")
    return rules


def default_cache_dir() -> Path:
    return (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "managym/judge_qa"
    )


def write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(content)
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_index(by_column: dict[Column, list[Question]], rules: set[str]) -> None:
    def compact(value: object) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    lines = [
        "{",
        f'  "since": {compact(SINCE)},',
        f'  "cr_effective_date": {compact(CR_EFFECTIVE_DATE.isoformat())},',
        f'  "cr_rules": {compact(sorted(rules))},',
        '  "columns": [',
        ",\n".join(
            "    "
            + compact(
                {
                    **asdict(column),
                    "questions": [
                        {
                            "anchor": question.anchor,
                            "cards": question.cards,
                            "cites": question.cites,
                        }
                        for question in entries
                    ],
                }
            )
            for column, entries in by_column.items()
        ),
        "  ]",
        "}",
    ]
    write_atomic(INDEX, ("\n".join(lines) + "\n").encode("utf-8"))


def fetch(cache_dir: Path, *, delay: float, timeout: float, retries: int) -> None:
    last_request = None

    def cached[T](url: str, path: Path, parse: Callable[[str], T]) -> T:
        nonlocal last_request
        try:
            return parse(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            pass

        request = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; mtg-rules-study/1.0)",
                "Accept-Encoding": "gzip",
            },
        )
        for attempt in range(retries + 1):
            if delay and last_request is not None:
                time.sleep(max(0, delay - (time.monotonic() - last_request)))
            last_request = time.monotonic()
            try:
                with urlopen(request, timeout=timeout) as response:
                    content = response.read()
                    if response.headers.get("Content-Encoding", "").lower() == "gzip":
                        content = gzip.decompress(content)
                result = parse(content.decode("utf-8-sig"))
            except HTTPError as error:
                error.close()
                transient = error.code in (408, 429) or 500 <= error.code < 600
                if not transient or attempt == retries:
                    raise OSError(f"{url}: {error}") from error
            except (
                URLError,
                ConnectionError,
                TimeoutError,
                IncompleteRead,
                EOFError,
                gzip.BadGzipFile,
                zlib.error,
                ValueError,
            ) as error:
                if attempt == retries:
                    raise OSError(f"{url}: {error}") from error
            else:
                write_atomic(path, content)
                return result
            if delay:
                time.sleep(min(30, 2 ** (1 + min(attempt, 4))))

    rules = cached(
        CR, cache_dir / f"MagicCompRules_{CR_EFFECTIVE_DATE:%Y%m%d}.txt", parse_rules
    )
    archive = cache_dir / "cranial_insertion"
    by_column = {}
    seen_ids = set()
    for year in ISSUES:
        filename = "archive.html" if year == 2025 else f"archive_{year}.html"
        url = f"{SITE}/archive?year={year}"
        columns = cached(
            url, archive / filename, lambda source: archive_columns(source, year)
        )
        for column in columns:
            if column.id in seen_ids:
                raise ValueError(
                    f"{url}: duplicate column ID {column.id} across archive years"
                )
            seen_ids.add(column.id)
            by_column[column] = cached(
                column.url,
                archive / f"article_{column.id}.html",
                lambda source: questions(column, source),
            )
        print(f"cached {year}: {len(columns)} columns", flush=True)
    write_index(by_column, rules)
    print(f"wrote {INDEX}: {len(by_column)} columns")


def load_index() -> tuple[list[Column], list[Question], set[str]]:
    columns = []
    scanned = []
    try:
        data = json.loads(INDEX.read_text(encoding="utf-8"))
        if data["since"] != SINCE:
            raise ValueError(f"expected since {SINCE}")
        if data["cr_effective_date"] != CR_EFFECTIVE_DATE.isoformat():
            raise ValueError(f"expected the {CR_EFFECTIVE_DATE} Comprehensive Rules")
        rules = data["cr_rules"]
        if (
            not isinstance(rules, list)
            or not rules
            or not all(isinstance(rule, str) and CITE.fullmatch(rule) for rule in rules)
        ):
            raise ValueError("invalid CR rules")
        years: Counter[int] = Counter()
        ids = set()
        for record in data["columns"]:
            column = Column(record["id"], record["date"], record["title"])
            if (
                type(column.id) is not int
                or column.id <= 0
                or column.id in ids
                or not isinstance(column.title, str)
                or not column.title
            ):
                raise ValueError(f"invalid or duplicate column {column.id}")
            ids.add(column.id)
            published = date.fromisoformat(column.date)
            if published.isoformat() != column.date:
                raise ValueError(f"invalid date for column {column.id}")
            years[published.year] += 1
            entries = record["questions"]
            if not isinstance(entries, list) or not entries:
                raise ValueError(f"column {column.id} has no questions")
            unanchored = (
                column.id == 4142
                and len(entries) == 20
                and entries[0]["anchor"] is None
            )
            include = column.date >= SINCE
            if include:
                columns.append(column)
            for ordinal, entry in enumerate(entries, 1):
                anchor = entry["anchor"]
                cards, cites = entry["cards"], entry["cites"]
                if anchor != (None if unanchored else f"q{ordinal}") or not all(
                    isinstance(values, list)
                    and all(isinstance(value, str) for value in values)
                    for values in (cards, cites)
                ):
                    raise ValueError(
                        f"invalid question {ordinal} in column {column.id}"
                    )
                if include:
                    scanned.append(Question(column, anchor, tuple(cards), tuple(cites)))
        if years != ISSUES:
            raise ValueError(f"expected archive counts {ISSUES}, got {dict(years)}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"stale index ({error}); run fetch") from error
    return columns, scanned, set(rules)


def in_scope(question: Question, faces: dict[str, str]) -> bool:
    if question.column.id in FOUNDATIONS_COLUMNS:
        return True
    names = {name_key(card) for card in question.cards} - BASIC_NAMES
    return names <= faces.keys() and (
        question.column.id in QUIZ_COLUMNS
        or any(faces[name].partition(".")[0] in SETS for name in names)
    )


def ignored_witnesses(rows: list[dict]) -> dict[str, str]:
    modules = {"rules": "tests/rules", "cards": "cards/tests/cards"}
    sources = {}
    reasons = {}
    for path in sorted({row["test"] for row in rows if row["status"] == "tested"}):
        suite, module, function = path.split("::")
        if suite not in modules or not all(
            re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in (module, function)
        ):
            raise ValueError(f"invalid witness path {path}")
        file = ROOT / "managym" / modules[suite] / f"{module}.rs"
        if file not in sources:
            sources[file] = file.read_text(encoding="utf-8")
        attributes = re.search(
            rf"^((?:#\[[^\n]+\]\s*\n)+)fn {function}\b", sources[file], re.M
        )
        if attributes and (
            ignored := re.search(r'^#\[ignore\s*=\s*"(.+)"\]', attributes[1], re.M)
        ):
            reasons[path] = ignored[1]
    return reasons


def check(
    columns: list[Column],
    scanned: list[Question],
    candidates: dict[str, Question],
    faces: dict[str, str],
    current_rules: set[str],
) -> bool:
    rows: dict[str, dict] = {}
    stale = []
    anchors = {question.url for question in scanned if question.anchor}
    for number, line in enumerate(LEDGER.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            url = row["url"]
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{LEDGER}:{number}: unreadable ledger row: {error!r}") from error
        if url in rows:
            raise ValueError(f"{LEDGER}:{number}: duplicate ledger URL {url}")
        rows[url] = row
        if url not in anchors:
            stale.append(f"{url}: no such question anchor in the archive window")
        elif url not in candidates:
            stale.append(f"{url}: no longer belongs to the census")
        else:
            question = candidates[url]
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
    covered = [row for url, row in rows.items() if url in candidates]

    def by_status(counts: Counter[str]) -> str:
        return (
            f"tested {counts['tested']}, blocked {counts['needs']}, "
            f"out-of-scope {counts['out-of-scope']}"
        )

    statuses = Counter(row["status"] for row in covered)
    ignored = ignored_witnesses(covered)
    print(f"index: {len(columns)} columns ({len(scanned)} questions) since {SINCE}")
    print(f"in-scope mined: {len(candidates)} ({by_status(statuses)})")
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
            print(f"{key}: {by_status(counts)}")
    for path, reason in ignored.items():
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
    downloader.add_argument("--cache-dir", type=Path)
    downloader.add_argument("--timeout", type=float, default=60)
    downloader.add_argument("--retries", type=int, default=3)
    commands.add_parser("mine")
    commands.add_parser("check")
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            if not math.isfinite(args.delay) or args.delay < 0:
                parser.error("--delay must be finite and nonnegative")
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                parser.error("--timeout must be finite and positive")
            if args.retries < 0:
                parser.error("--retries must be nonnegative")
            fetch(
                args.cache_dir or default_cache_dir(),
                delay=args.delay,
                timeout=args.timeout,
                retries=args.retries,
            )
            return 0
        columns, scanned, current_rules = load_index()
        faces = catalog_faces(ROOT)
        candidates = {
            question.url: question for question in scanned if in_scope(question, faces)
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
