"""Imitate human Limited builds one card at a time: pool and partial deck in, next card out.

For MTG-349, beside `deck_imitation.py`. That builder decides every card
independently, so a pool with two reasonable builds gets a mixture of both.
`SequentialBuilder` instead scores the next card given the cards already in
the deck, basics included, and `build` adds its best card forty times, so each
choice follows from the earlier ones.

A human deck is a set, so training shows a uniformly random part of it and
asks for any card still missing: the target is the missing copies' share per
card, which is the expected next card under a uniformly random order.

    uv run python experiments/deck_sequential.py \\
        --corpus experiments/data/mtg282/pools-v2/corpus.json --out <dir>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import torch
from torch import Tensor, nn

from manabot.model.semantic_cards import SemanticCardEncoder
from manabot.pools import Pool, PoolCorpus
import managym

sys.path.insert(0, str(Path(__file__).parent))
from deck_imitation import (  # noqa: E402
    DECK_SIZE,
    MAX_COPIES,
    Vocabulary,
    overlap,
    spells,
    trained_sample,
)

# Counts of one card already in the deck are clamped to this for their embedding.
MAX_TAKEN = 20


# --------------------------------------------------------------------------
# Data


@dataclass(frozen=True)
class Pools:
    """Padded pools, one token per distinct pool card and then one per basic.

    All int64 [b, t]. `cards`: name index, 0 for padding. `copies`: pool copies
    clamped for the embedding, 0 for basics. `available`: copies that may be
    taken (a basic has DECK_SIZE). `human`: copies in the human's deck.
    """

    cards: Tensor
    copies: Tensor
    available: Tensor
    human: Tensor

    def rows(self, chosen: Tensor) -> Pools:
        return Pools(self.cards[chosen], self.copies[chosen], self.available[chosen], self.human[chosen])


def token_names(pool: Pool, vocabulary: Vocabulary) -> list[str]:
    return [*sorted(pool.cards), *vocabulary.basics]


def encode(pools: list[Pool], vocabulary: Vocabulary) -> Pools:
    index = vocabulary.index()
    first_basic = len(vocabulary.cards) + 1
    longest = max(len(pool.cards) for pool in pools) + len(vocabulary.basics)
    cards = torch.zeros((len(pools), longest), dtype=torch.int64)
    copies, available, human = torch.zeros_like(cards), torch.zeros_like(cards), torch.zeros_like(cards)
    for row, pool in enumerate(pools):
        for slot, name in enumerate(token_names(pool, vocabulary)):
            if name in pool.cards:
                cards[row, slot] = index[name]
                copies[row, slot] = min(pool.cards[name], MAX_COPIES)
                available[row, slot] = pool.cards[name]
            else:
                cards[row, slot] = first_basic + vocabulary.basics.index(name)
                available[row, slot] = DECK_SIZE
            human[row, slot] = min(pool.human_build.get(name, 0), int(available[row, slot]))
    return Pools(cards=cards, copies=copies, available=available, human=human)


def random_part(human: Tensor, generator: torch.Generator) -> Tensor:
    """For each row, a uniformly random proper part of the human deck: a
    uniform size from 0 to one short of the deck, then that many of its copies
    without replacement. human: [b, t] counts. Returns taken counts [b, t]."""
    taken = torch.zeros_like(human)
    for row in range(human.shape[0]):
        copies = torch.repeat_interleave(torch.arange(human.shape[1]), human[row])
        size = int(torch.randint(len(copies), (1,), generator=generator))
        chosen = copies[torch.randperm(len(copies), generator=generator)[:size]]
        taken[row] = torch.bincount(chosen, minlength=human.shape[1])
    return taken


# --------------------------------------------------------------------------
# Model


class ProgramCards(nn.Module):
    """Card vectors computed from each card's rules program, trained here.

    The play model's `SemanticCardEncoder` (token embedding, then a GRU over
    the card's learning tokens) with the builder's own weights: every gradient
    step re-encodes the programs of the cards in the batch. `names` are the
    builder's card and basic names in vocabulary order; index 0 is padding.
    """

    def __init__(self, names: tuple[str, ...], width: int) -> None:
        super().__init__()
        self.encoder = SemanticCardEncoder("world", width)
        definitions = {
            row["registry_name"]: row["card_def_id"]
            for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
            if row["eligibility"] == "eligible"
        }
        ids = torch.tensor([0, *(definitions[name] + 1 for name in names)])
        self.catalog_rows: Tensor
        self.register_buffer("catalog_rows", self.encoder.definition_rows[ids])

    def forward(self, cards: Tensor) -> Tensor:
        rows = self.catalog_rows[cards]
        used = rows.unique()
        return self.encoder.definitions(used[used > 0])[rows]

    def load_play_model(self, state: dict[str, Tensor]) -> None:
        """Start from a play model's token embedding and GRU (`semantic_cards.*`
        of its state dict). Its extra record rows after the card tokens are dropped."""
        rows = self.encoder.token_embedding.weight.shape[0]
        own = self.encoder.state_dict()
        for name in own:
            if name == "token_embedding.weight" or name.startswith("encoder."):
                own[name] = state[f"semantic_cards.{name}"][:rows] if name == "token_embedding.weight" else state[f"semantic_cards.{name}"]
        self.encoder.load_state_dict(own)


class SequentialBuilder(nn.Module):
    """Next-card logits over a pool's tokens, given the deck so far.

    Each token is its name, its pool copies, how many of it the deck already
    holds, and the deck's size so far. A transformer lets every token see the
    pool and the partial deck together; one logit per token is the score for
    adding one more of it. There is no stop choice: a deck ends at DECK_SIZE.
    """

    def __init__(
        self,
        cards: int,
        basics: int,
        *,
        width: int,
        layers: int,
        heads: int,
        dropout: float,
        card_vectors: Tensor | None = None,
        program_names: tuple[str, ...] | None = None,
    ) -> None:
        """`card_vectors` ([cards + basics + 1, d], row 0 zero) replaces the
        learned per-name embedding with a learned projection of fixed vectors,
        such as a play model's encoding of each card's rules."""
        super().__init__()
        self.card: nn.Module
        if program_names is not None:
            self.card = ProgramCards(program_names, width)
        elif card_vectors is None:
            self.card = nn.Embedding(cards + basics + 1, width, padding_idx=0)
        else:
            fixed = nn.Embedding.from_pretrained(card_vectors, freeze=True, padding_idx=0)
            self.card = nn.Sequential(fixed, nn.Linear(card_vectors.shape[1], width))
        self.copies = nn.Embedding(MAX_COPIES + 1, width)
        self.taken = nn.Embedding(MAX_TAKEN + 1, width)
        self.size = nn.Embedding(DECK_SIZE + 1, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=4 * width, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.score = nn.Linear(width, 1)

    def forward(self, pools: Pools, taken: Tensor) -> Tensor:
        """Logits [b, t]; tokens with no copy left to take are -inf."""
        size = taken.sum(dim=1, keepdim=True).clamp(max=DECK_SIZE)
        tokens = (
            self.card(pools.cards)
            + self.copies(pools.copies)
            + self.taken(taken.clamp(max=MAX_TAKEN))
            + self.size(size)
        )
        encoded = self.encoder(tokens, src_key_padding_mask=pools.cards == 0)
        return self.score(encoded).squeeze(-1).masked_fill(taken >= pools.available, float("-inf"))


def loss(model: SequentialBuilder, pools: Pools, taken: Tensor) -> Tensor:
    """Cross-entropy between the next-card distribution and the missing
    copies' share per token (the human deck minus `taken`, normalised)."""
    missing = (pools.human - taken).clamp(min=0).to(torch.float32)
    target = missing / missing.sum(dim=1, keepdim=True)
    log_probabilities = model(pools, taken).log_softmax(dim=-1)
    # A token that cannot be taken has target 0 and log-probability -inf.
    return -(target * log_probabilities.masked_fill(target == 0, 0.0)).sum(dim=1).mean()


def build(model: SequentialBuilder, pools: Pools, first_basic: int) -> Tensor:
    """Greedy decks for every row: DECK_SIZE additions. Returns counts [b, t].

    Each addition first decides land or spell by which holds more of the
    next-card probability, then takes the best token of that kind. Taking the
    single most probable token instead over-picks basics: a deck's eight
    Islands share one token while its spells are spread over twenty, so the
    Island token stays the largest long after enough have been taken (measured:
    20.7 basics a deck against the humans' 15.3).
    """
    taken = torch.zeros_like(pools.cards)
    rows = torch.arange(pools.cards.shape[0])
    basic = pools.cards >= first_basic
    with torch.no_grad():
        for _ in range(DECK_SIZE):
            probabilities = model(pools, taken).softmax(dim=-1)
            land = (probabilities * basic).sum(dim=1, keepdim=True) > 0.5
            taken[rows, probabilities.masked_fill(basic != land, -1.0).argmax(dim=1)] += 1
    return taken


def train(
    model: SequentialBuilder, pools: Pools, *, epochs: int, batch_size: int, generator: torch.Generator
) -> None:
    """Each epoch shows every pool once with a fresh random part of its deck."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        model.train()
        taken = random_part(pools.human, generator)
        for chosen in torch.randperm(pools.cards.shape[0], generator=generator).split(batch_size):
            optimizer.zero_grad()
            loss(model, pools.rows(chosen), taken[chosen]).backward()
            optimizer.step()
        schedule.step()
    model.eval()


# --------------------------------------------------------------------------
# Entry point


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-ids", type=Path, help="JSON list of pool ids to hold out instead of the corpus split")
    parser.add_argument("--trained", type=int, default=0, help="also write decks for this many training pools")
    parser.add_argument("--weights", type=Path, help="load these weights instead of training")
    parser.add_argument("--programs", action="store_true", help="card vectors from a GRU over rules programs, trained here")
    parser.add_argument("--program-init", type=Path, help="adopted play-model state dict to start the program encoder from")
    parser.add_argument("--card-vectors", type=Path, help="torch file {card name: vector} used in place of name embeddings")
    arguments = parser.parse_args()

    corpus = PoolCorpus.read(arguments.corpus)
    basics = tuple(sorted(corpus.provenance.basic_lands, key="Plains Island Swamp Mountain Forest".split().index))
    vocabulary = Vocabulary(cards=tuple(sorted({name for pool in corpus.pools for name in pool.cards})), basics=basics)
    if arguments.score_ids is None:
        scored = {pool.id for pool in corpus.pools if pool.split == "held_out"}
    else:
        scored = set(json.loads(arguments.score_ids.read_text()))
    train_pools = [pool for pool in corpus.pools if pool.id not in scored]
    held_out = [pool for pool in corpus.pools if pool.id in scored]

    generator = torch.Generator().manual_seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    card_vectors = None
    if arguments.card_vectors is not None:
        by_name: dict[str, Tensor] = torch.load(arguments.card_vectors)
        rows = [by_name[name] for name in (*vocabulary.cards, *basics)]
        card_vectors = torch.stack([torch.zeros_like(rows[0]), *rows])
    model = SequentialBuilder(
        len(vocabulary.cards),
        len(basics),
        width=arguments.width,
        layers=2,
        heads=4,
        dropout=0.1,
        card_vectors=card_vectors,
        program_names=(*vocabulary.cards, *basics) if arguments.programs else None,
    )
    if arguments.program_init is not None:
        assert isinstance(model.card, ProgramCards)
        model.card.load_play_model(torch.load(arguments.program_init))
    arguments.out.mkdir(parents=True, exist_ok=True)
    if arguments.weights is None:
        train(model, encode(train_pools, vocabulary), epochs=arguments.epochs, batch_size=32, generator=generator)
        torch.save(model.state_dict(), arguments.out / "weights.pt")
    else:
        model.load_state_dict(torch.load(arguments.weights))
        model.eval()

    def report(pools: list[Pool]) -> tuple[dict[str, float], dict[str, dict[str, dict[str, int]]]]:
        encoded = encode(pools, vocabulary)
        with torch.no_grad():
            next_card = float(loss(model, encoded, random_part(encoded.human, generator)))
        built = build(model, encoded, len(vocabulary.cards) + 1)
        decks, overlaps, kinds, lands, human_lands = {}, [], [], [], []
        for row, pool in enumerate(pools):
            names = token_names(pool, vocabulary)
            deck = {name: int(count) for name, count in zip(names, built[row], strict=False) if count}
            decks[pool.id] = {"sequential": deck}
            overlaps.append(overlap(spells(deck, basics), spells(pool.human_build, basics)))
            kinds.append(float({n for n in basics if deck.get(n)} == {n for n in basics if pool.human_build.get(n)}))
            lands.append(sum(deck.get(n, 0) for n in basics))
            human_lands.append(sum(pool.human_build.get(n, 0) for n in basics))
        count = len(pools)
        return {
            "pools": count,
            "next_card_loss": next_card,
            "overlap_built": sum(overlaps) / count,
            "same_basic_kinds": sum(kinds) / count,
            "built_basics_mean": sum(lands) / count,
            "human_basics_mean": sum(human_lands) / count,
        }, decks

    held_scores, decks = report(held_out)
    scores = {"held_out": held_scores}
    trained = trained_sample(train_pools, arguments.trained)
    if trained:
        scores["trained"], trained_decks = report(trained)
        decks.update(trained_decks)
    (arguments.out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    (arguments.out / "decks.json").write_text(json.dumps(decks, indent=1, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
