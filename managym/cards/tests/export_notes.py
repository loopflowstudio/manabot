"""Temporary migration tool: the `//` comments of the Rust card sources, keyed
by the row each belongs to. Prints {row: [note]} as JSON on stdout.

A comment belongs to the card function around or above it, or to the helper only
that card calls. Shared helpers' comments describe Rust composition and, with
section headers and module docs (`//!`), are listed on stderr, not carried.
"""

import collections
import json
import pathlib
import re
import sys

CARDS = pathlib.Path(__file__).resolve().parents[1]
SOURCES = [
    path
    for path in sorted(CARDS.glob("src/*.rs"))
    if path.name not in ("lib.rs", "collation.rs", "printings.rs")
] + [CARDS / "shared/src/lib.rs"]
ROWS = ("CardDefinition", "TokenDefinition", "EmblemDefinition", "MeldResultDefinition")
KEY = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
TOKEN = re.compile(
    r"(?P<line>//[^\n]*)|(?P<block>/\*.*?\*/)"
    r'|(?P<raw>r(?P<hash>#*)".*?"(?P=hash))'
    r'|(?P<str>"(?:\\.|[^"\\])*")'
    r"|(?P<char>'(?:\\.[^']*|[^'\\])')"
    r"|(?P<word>[A-Za-z_]\w*)|(?P<punct>->|\S)",
    re.S,
)


def functions(source):
    """Yield (name, signature, comments, strings, words) per top-level item."""
    tokens = [(m.lastgroup, m.group()) for m in TOKEN.finditer(source)]
    comments, signature, strings, words = [], [], [], []
    depth, nesting, name, line = 0, 0, None, None
    previous_end = 0
    for match, (kind, text) in zip(TOKEN.finditer(source), tokens):
        gap = source[previous_end : match.start()]
        previous_end = match.end()
        if kind == "block":
            sys.exit("block comments are not handled")
        if kind == "line":
            if text.startswith("//!"):
                print("module doc:", text, file=sys.stderr)
                continue
            body = re.sub(r"^///? ?", "", text)
            # Consecutive comment lines are one note.
            if line is not None and gap.count("\n") == 1:
                comments[-1] += "\n" + body
            else:
                comments.append(body)
            line = match.start()
            continue
        line = None
        if kind in ("str", "raw"):
            strings.append(text[1:-1])
        if kind == "word":
            if words and words[-1] == "fn" and depth == 0:
                name = text
            words.append(text)
        if depth == 0:
            signature.append(text)
        if text in ("(", "["):
            nesting += 1
        elif text in (")", "]"):
            nesting -= 1
        elif text == "{":
            depth += 1
        elif text == "}":
            depth -= 1
        end = depth == 0 and nesting == 0 and text in ("}", ";")
        if end:
            yield name, " ".join(signature), comments, strings, words
            comments, signature, strings, words, name = [], [], [], [], None
    if comments:
        yield None, "", comments, [], []


def main():
    rows, helpers, orphans = {}, {}, []
    for path in SOURCES:
        for name, signature, comments, strings, words in functions(path.read_text()):
            returns = (
                signature.rsplit("->", 1)[-1].strip(" {") if "->" in signature else ""
            )
            prefix = {"TokenDefinition": "token.", "EmblemDefinition": "emblem."}.get(
                returns, f"{path.stem}."
            )
            key = next(
                (s for s in strings if KEY.match(s) and s.startswith(prefix)), None
            )
            item = {"comments": comments, "calls": set(words), "file": path.stem}
            if returns == "MeldResultDefinition":
                rows[name] = item
            elif returns in ROWS and key:
                if key in rows:
                    sys.exit(f"{key} is written twice")
                rows[key] = item
            elif name:
                scope = None if path.name == "lib.rs" else path.stem
                helpers[(scope, name)] = item
            elif comments:
                orphans += [(path.name, text) for text in comments]

    def reached(row):
        """The helpers `row` calls, directly or through another helper."""
        seen = []
        queue = [(row["file"], word) for word in sorted(row["calls"])]
        while queue:
            file, word = queue.pop(0)
            for found in ((file, word), (None, word)):
                if found in helpers and found not in seen:
                    seen.append(found)
                    queue += [
                        (helpers[found]["file"], w)
                        for w in sorted(helpers[found]["calls"])
                    ]
                    break
        return seen

    calls = {key: reached(row) for key, row in rows.items()}
    callers = collections.Counter(
        helper for found in calls.values() for helper in found
    )
    notes = {}
    for key, row in rows.items():
        own = [
            text
            for helper in calls[key]
            if callers[helper] == 1
            for text in helpers[helper]["comments"]
        ]
        if row["comments"] + own:
            notes[key] = row["comments"] + own

    for helper, found in sorted(helpers.items(), key=str):
        if callers[helper] != 1:
            for text in found["comments"]:
                orphans.append((f"{helper[0]}::{helper[1]}", text))
    for where, text in orphans:
        print("unattached:", where, text.replace("\n", " "), file=sys.stderr)
    print(f"{len(rows)} rows, {len(notes)} with notes", file=sys.stderr)
    json.dump(notes, sys.stdout)


if __name__ == "__main__":
    main()
