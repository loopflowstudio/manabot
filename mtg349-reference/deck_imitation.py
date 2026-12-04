"""Imitate human Limited builds: pool in, 40-card deck out, no games.

A small supervised baseline for MTG-349. `PoolBuilder` reads a drafted pool as
a set of card tokens and predicts, for each card, how many copies the human
played, and for each basic land, how many the human added. `build` turns those
predictions into a legal 40-card deck. `main` trains on the frozen corpus's
training split, scores the held-out split against the context-free play-rate
ranking, and writes held-out builds beside the human ones for reading.

Card identity is a learned embedding per name, so this model knows only the
cards in the corpus; it is a reference point, not the builder to extend to a
new set.

    uv run python experiments/deck_imitation.py \
        --corpus experiments/data/mtg282/pools-v2/corpus.json --out <dir>
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random

import torch
from torch import Tensor, nn

import managym
from manabot.pools import Pool, PoolCorpus

DECK_SIZE = 40
# Copies of one card a pool holds are clamped to this for the count embedding
# and the keep-count classes; the corpus maximum is far below it.
MAX_COPIES = 6
# Classes for one basic's count in a deck.
MAX_BASIC = 18
COLORS = "WUBRG"


# --------------------------------------------------------------------------
# Data


@dataclass(frozen=True)
class Vocabulary:
    cards: tuple[str, ...]
    basics: tuple[str, ...]

    def index(self) -> dict[str, int]:
        # Index 0 is padding.
        return {name: i + 1 for i, name in enumerate(self.cards)}


@dataclass(frozen=True)
class Batch:
    """Padded pools. `cards`, `copies`, `kept`: int64 [b, t]; `basics`: int64 [b, 5]."""

    cards: Tensor
    copies: Tensor
    kept: Tensor
    basics: Tensor

    @property
    def padding(self) -> Tensor:
        return self.cards == 0


def encode(pools: list[Pool], vocabulary: Vocabulary) -> Batch:
    index = vocabulary.index()
    longest = max(len(pool.cards) for pool in pools)
    cards = torch.zeros((len(pools), longest), dtype=torch.int64)
    copies = torch.zeros_like(cards)
    kept = torch.zeros_like(cards)
    basics = torch.zeros((len(pools), len(vocabulary.basics)), dtype=torch.int64)
    for row, pool in enumerate(pools):
        for slot, (name, count) in enumerate(sorted(pool.cards.items())):
            cards[row, slot] = index[name]
            copies[row, slot] = min(count, MAX_COPIES)
            kept[row, slot] = min(pool.human_build.get(name, 0), MAX_COPIES)
        for slot, name in enumerate(vocabulary.basics):
            basics[row, slot] = min(pool.human_build.get(name, 0), MAX_BASIC - 1)
    return Batch(cards=cards, copies=copies, kept=kept, basics=basics)


# --------------------------------------------------------------------------
# Model


class PoolBuilder(nn.Module):
    """Per-card keep counts and per-basic land counts from the whole pool.

    Each distinct pool card is one token (name embedding plus copies
    embedding). A transformer lets every card see the rest of the pool, which
    is what a context-free ranking cannot do: whether a card is kept depends
    on the colours the pool supports.
    """

    def __init__(self, cards: int, *, width: int, layers: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.card = nn.Embedding(cards + 1, width, padding_idx=0)
        self.copies = nn.Embedding(MAX_COPIES + 1, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=4 * width, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.keep = nn.Linear(width, MAX_COPIES + 1)
        self.basics = nn.Linear(width, len(COLORS) * MAX_BASIC)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Returns keep logits [b, t, MAX_COPIES + 1] (classes above a card's
        copies masked out) and basic-count logits [b, 5, MAX_BASIC]."""
        tokens = self.card(batch.cards) + self.copies(batch.copies)
        encoded = self.encoder(tokens, src_key_padding_mask=batch.padding)
        keep = self.keep(encoded)
        classes = torch.arange(MAX_COPIES + 1, device=keep.device)
        keep = keep.masked_fill(classes > batch.copies.unsqueeze(-1), float("-inf"))
        real = (~batch.padding).unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * real).sum(dim=1) / real.sum(dim=1)
        return keep, self.basics(pooled).view(-1, len(COLORS), MAX_BASIC)


def loss(model: PoolBuilder, batch: Batch) -> Tensor:
    """Cross-entropy on each real card's kept count plus each basic's count."""
    keep, basics = model(batch)
    real = ~batch.padding
    keep_loss = nn.functional.cross_entropy(keep[real], batch.kept[real])
    basic_loss = nn.functional.cross_entropy(basics.reshape(-1, MAX_BASIC), batch.basics.reshape(-1))
    return keep_loss + basic_loss


# --------------------------------------------------------------------------
# Building decks


def copy_scores(keep_logits: Tensor, copies: Tensor) -> Tensor:
    """P(at least k copies kept) for k = 1..MAX_COPIES, zero past a card's copies.

    keep_logits: [t, MAX_COPIES + 1]; copies: [t]. Returns [t, MAX_COPIES].
    Ranking individual copies by this fills a deck to any non-basic count.
    """
    probabilities = keep_logits.softmax(dim=-1)
    at_least = probabilities.flip(-1).cumsum(-1).flip(-1)[:, 1:]
    ks = torch.arange(1, MAX_COPIES + 1)
    return at_least.masked_fill(ks > copies.unsqueeze(-1), 0.0)


def top_copies(scores: Tensor, names: list[str], count: int) -> Counter[str]:
    """The `count` best copies; scores is [t, MAX_COPIES] with zeros where no copy exists."""
    flat = scores.flatten()
    available = int((flat > 0).sum())
    chosen = flat.topk(min(count, available)).indices // scores.shape[1]
    return Counter(names[int(slot)] for slot in chosen)


def build(model: PoolBuilder, pool: Pool, vocabulary: Vocabulary) -> dict[str, int]:
    """A 40-card deck: the model's basic counts, then its best non-basic copies."""
    batch = encode([pool], vocabulary)
    with torch.no_grad():
        keep, basics = model(batch)
    names = sorted(pool.cards)
    basic_counts = basics[0].argmax(dim=-1)
    deck = Counter(
        {name: int(count) for name, count in zip(vocabulary.basics, basic_counts, strict=True) if count > 0}
    )
    spells = DECK_SIZE - sum(deck.values())
    deck.update(top_copies(copy_scores(keep[0], batch.copies[0]), names, spells))
    return dict(deck)


# --------------------------------------------------------------------------
# Baseline and scoring


def play_rates(pools: list[Pool]) -> dict[str, float]:
    """Each card's share of pool copies that the human played, over `pools`."""
    played: Counter[str] = Counter()
    held: Counter[str] = Counter()
    for pool in pools:
        for name, count in pool.cards.items():
            held[name] += count
            played[name] += min(pool.human_build.get(name, 0), count)
    return {name: played[name] / held[name] for name in held}


def ranking_spells(pool: Pool, rates: dict[str, float], count: int) -> Counter[str]:
    copies = [name for name, held in sorted(pool.cards.items()) for _ in range(held)]
    copies.sort(key=lambda name: -rates.get(name, 0.0))
    return Counter(copies[:count])


def ranking_deck(pool: Pool, rates: dict[str, float], basics: tuple[str, ...]) -> dict[str, int]:
    """The human's own basics with the play-rate ranking's non-basics: card choice only."""
    lands = {name: count for name, count in pool.human_build.items() if name in basics}
    return {**lands, **ranking_spells(pool, rates, DECK_SIZE - sum(lands.values()))}


def random_deck(pool: Pool, basics: tuple[str, ...], generator: torch.Generator) -> dict[str, int]:
    """The human's own basics with uniformly random pool copies: the floor a score must see."""
    lands = {name: count for name, count in pool.human_build.items() if name in basics}
    copies = [name for name, held in sorted(pool.cards.items()) for _ in range(held)]
    order = torch.randperm(len(copies), generator=generator).tolist()
    chosen = Counter(copies[slot] for slot in order[: DECK_SIZE - sum(lands.values())])
    return {**lands, **chosen}


def trained_sample(train: list[Pool], count: int) -> list[Pool]:
    """A fixed sample of training pools, to score a builder on pools it learned from."""
    ordered = sorted(train, key=lambda pool: pool.id)
    return random.Random("mtg-349-trained").sample(ordered, min(count, len(ordered)))


def spells(deck: dict[str, int], basics: tuple[str, ...]) -> Counter[str]:
    return Counter({name: count for name, count in deck.items() if name not in basics})


def overlap(mine: Counter[str], human: Counter[str]) -> float:
    return sum((mine & human).values()) / sum(human.values())


@dataclass(frozen=True)
class Scores:
    """Held-out means. Overlaps are shares of the human's non-basic copies."""

    ranking_overlap_at_human_count: float
    model_overlap_at_human_count: float
    model_overlap_built: float
    same_basic_kinds: float
    basic_total_error: float
    built_basics_mean: float
    human_basics_mean: float


def score(model: PoolBuilder, held_out: list[Pool], train: list[Pool], vocabulary: Vocabulary) -> Scores:
    rates = play_rates(train)
    batch = encode(held_out, vocabulary)
    with torch.no_grad():
        keep, _ = model(batch)
    ranking, at_count, built, kinds, error, built_basics, human_basics = [], [], [], [], [], [], []
    for row, pool in enumerate(held_out):
        human = spells(pool.human_build, vocabulary.basics)
        count = sum(human.values())
        names = sorted(pool.cards)
        ranking.append(overlap(ranking_spells(pool, rates, count), human))
        scores = copy_scores(keep[row, : len(names)], batch.copies[row, : len(names)])
        at_count.append(overlap(top_copies(scores, names, count), human))
        deck = build(model, pool, vocabulary)
        built.append(overlap(spells(deck, vocabulary.basics), human))
        mine = {name: deck.get(name, 0) for name in vocabulary.basics}
        theirs = {name: pool.human_build.get(name, 0) for name in vocabulary.basics}
        kinds.append(float({n for n, c in mine.items() if c} == {n for n, c in theirs.items() if c}))
        error.append(abs(sum(mine.values()) - sum(theirs.values())))
        built_basics.append(sum(mine.values()))
        human_basics.append(sum(theirs.values()))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    return Scores(
        ranking_overlap_at_human_count=mean(ranking),
        model_overlap_at_human_count=mean(at_count),
        model_overlap_built=mean(built),
        same_basic_kinds=mean(kinds),
        basic_total_error=mean(error),
        built_basics_mean=mean(built_basics),
        human_basics_mean=mean(human_basics),
    )


# --------------------------------------------------------------------------
# Reading builds


def card_labels() -> dict[str, str]:
    """`<mana value> <colours>` per card name, from the engine's definitions."""
    labels: dict[str, str] = {}
    for definition in json.loads(managym.card_definitions_json()):
        cost = definition["mana_cost"]
        if cost is None:
            labels[definition["name"]] = "land"
            continue
        colours = "".join(letter for letter, pips in zip(COLORS, cost["cost"], strict=False) if pips)
        labels[definition["name"]] = f"{cost['mana_value']} {colours or 'C'}"
    return labels


def side_by_side(model: PoolBuilder, pools: list[Pool], vocabulary: Vocabulary) -> str:
    """Markdown: for each pool, cards both played, only the model, only the human, and unused."""
    labels = card_labels()

    def listed(cards: Counter[str]) -> str:
        ordered = sorted(cards.items(), key=lambda item: (labels.get(item[0], "?")[2:], labels.get(item[0], "?"), item[0]))
        return "\n".join(f"- {count} {name} ({labels.get(name, '?')})" for name, count in ordered) or "- none"

    sections = []
    for pool in pools:
        mine, human = Counter(build(model, pool, vocabulary)), Counter(pool.human_build)
        unused = Counter(pool.cards) - mine - human
        both = mine & human
        sections.append(
            f"## Pool {pool.id[:8]}\n\n"
            f"Shared {sum(both.values())} of {DECK_SIZE}.\n\n"
            f"### Both\n{listed(both)}\n\n"
            f"### Model only\n{listed(mine - human)}\n\n"
            f"### Human only\n{listed(human - mine)}\n\n"
            f"### Neither played\n{listed(unused)}\n"
        )
    return "# Held-out builds: model beside human\n\n" + "\n".join(sections)


# --------------------------------------------------------------------------
# Entry point


def train(model: PoolBuilder, batch: Batch, *, epochs: int, batch_size: int, generator: torch.Generator) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    rows = batch.cards.shape[0]
    for _ in range(epochs):
        model.train()
        for chosen in torch.randperm(rows, generator=generator).split(batch_size):
            part = Batch(batch.cards[chosen], batch.copies[chosen], batch.kept[chosen], batch.basics[chosen])
            optimizer.zero_grad()
            loss(model, part).backward()
            optimizer.step()
        schedule.step()
    model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=20)
    parser.add_argument(
        "--score-ids",
        type=Path,
        help="JSON list of pool ids to hold out instead of the corpus split (pools a pilot can play)",
    )
    parser.add_argument("--trained", type=int, default=0, help="also write decks for this many training pools")
    arguments = parser.parse_args()

    corpus = PoolCorpus.read(arguments.corpus)
    basics = tuple(sorted(corpus.provenance.basic_lands, key="Plains Island Swamp Mountain Forest".split().index))
    vocabulary = Vocabulary(cards=tuple(sorted({name for pool in corpus.pools for name in pool.cards})), basics=basics)
    if arguments.score_ids is None:
        train_pools = [pool for pool in corpus.pools if pool.split == "train"]
        held_out = [pool for pool in corpus.pools if pool.split == "held_out"]
    else:
        scored = set(json.loads(arguments.score_ids.read_text()))
        train_pools = [pool for pool in corpus.pools if pool.id not in scored]
        held_out = [pool for pool in corpus.pools if pool.id in scored]

    generator = torch.Generator().manual_seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    model = PoolBuilder(len(vocabulary.cards), width=arguments.width, layers=2, heads=4, dropout=0.1)
    train(model, encode(train_pools, vocabulary), epochs=arguments.epochs, batch_size=32, generator=generator)

    scores = score(model, held_out, train_pools, vocabulary)
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "scores.json").write_text(json.dumps(scores.__dict__, indent=2) + "\n")
    rates = play_rates(train_pools)
    decks = {
        pool.id: {
            "human": pool.human_build,
            "model": build(model, pool, vocabulary),
            "ranking": ranking_deck(pool, rates, vocabulary.basics),
            "random": random_deck(pool, vocabulary.basics, generator),
        }
        for pool in [*held_out, *trained_sample(train_pools, arguments.trained)]
    }
    (arguments.out / "decks.json").write_text(json.dumps(decks, indent=1, sort_keys=True) + "\n")
    (arguments.out / "builds.md").write_text(side_by_side(model, held_out[: arguments.show], vocabulary))
    print(json.dumps(scores.__dict__, indent=2))


if __name__ == "__main__":
    main()
