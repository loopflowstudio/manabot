"""Read Wizards' archived article body and registered decklists from HTML."""

from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser

VOID = frozenset(
    "area base br col embed hr img input link meta param source track wbr".split()
)
BREAK = frozenset("br div h1 h2 h3 h4 h5 hr li p tr".split())
CONTENT = "content-detail-page-of-an-article"
OVERVIEW = "sorted-by-overview-container"
SIDEBOARD = "sorted-by-sideboard-container"


@dataclass
class Decklist:
    title: str = ""
    main: Counter[str] = field(default_factory=Counter)
    sideboard: Counter[str] = field(default_factory=Counter)


class CoverageHTML(HTMLParser):
    """Track visible article paragraphs and the default view of each deck widget."""

    def __init__(self) -> None:
        super().__init__()
        self.article: list[str] = []
        self.decks: list[Decklist] = []
        self.tags: list[tuple[str, str]] = []
        self.text: list[str] = []
        self.count: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        props = dict(attrs)
        classes = (props.get("class") or "").split()
        marker = next(
            (
                name
                for name in (
                    OVERVIEW,
                    SIDEBOARD,
                    "deck-group",
                    "card-count",
                    "card-name",
                )
                if name in classes
            ),
            "",
        )
        if props.get("id") == CONTENT:
            marker = CONTENT
        if marker == "deck-group":
            self.decks.append(Decklist())
        if tag in BREAK:
            self.article_break()
        if tag not in VOID:
            self.tags.append((tag, marker))

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.tags) - 1, -1, -1):
            if self.tags[index][0] == tag:
                break
        else:
            return
        if tag in BREAK:
            self.article_break()
        tags = self.tags[index:]
        for element, marker in reversed(tags):
            if element == "h4" and self.in_deck():
                self.decks[-1].title = self.take_text()
            elif marker == "card-count":
                text = self.take_text()
                self.count = int(text) if text.isascii() and text.isdecimal() else None
            elif marker == "card-name":
                name = self.take_text()
                if name and self.count and self.in_deck():
                    deck = self.decks[-1]
                    if ("div", SIDEBOARD) in self.tags:
                        deck.sideboard[name] += self.count
                    elif ("div", OVERVIEW) in self.tags:
                        deck.main[name] += self.count
                self.count = None
        del self.tags[index:]

    def handle_data(self, data: str) -> None:
        if self.in_deck():
            if any(
                tag == "h4" or marker in ("card-count", "card-name")
                for tag, marker in self.tags
            ):
                self.text.append(data)
        elif self.in_article():
            self.article.append(data)

    def in_deck(self) -> bool:
        return ("div", "deck-group") in self.tags

    def in_article(self) -> bool:
        return ("div", CONTENT) in self.tags and all(
            tag not in ("script", "style") and marker != "deck-group"
            for tag, marker in self.tags
        )

    def article_break(self) -> None:
        if self.in_article():
            self.article.append("\n")

    def take_text(self) -> str:
        value = " ".join("".join(self.text).split())
        self.text.clear()
        return value


def read_coverage_html(raw: bytes) -> tuple[str, list[Decklist]]:
    page = CoverageHTML()
    page.feed(raw.decode("utf-8-sig", errors="replace"))
    page.close()
    return (
        "\n".join(
            line
            for raw_line in "".join(page.article).splitlines()
            if (line := " ".join(raw_line.split()))
        ),
        [deck for deck in page.decks if deck.title and deck.main],
    )
