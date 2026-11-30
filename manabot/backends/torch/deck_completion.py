"""A card-program decoder with one causal path per residual deck multiset.

The nonbasic draw order makes a suffix capacity test sufficient: only the
last chosen card can have spent copies within the still-reachable suffix.
Teacher forcing evaluates all those nonbasic steps together. Sampling walks
the same conditional heads and capacity bounds.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch import arrays
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.belief.deck_belief import Format, format_cards
from manabot.belief.deck_completion import (
    FORMAT,
    DeckCompleterMetadata,
    completion_order,
    completion_sort_keys,
    parse_deck_completer_metadata,
)
from manabot.infra.files import atomic_output
from manabot.model.writer_catalog import writer_catalog
from manabot.policy.binding import packed, rebind_program_tokens
from manabot.policy.catalog import CatalogTables, catalog_tables
from manabot.policy.checkpoint import (
    decode_safetensors,
    encode_safetensors,
    safetensor_parts,
)
from manabot.policy.prepare import catalog_programs
import managym


def completion_catalog() -> CatalogTables:
    return catalog_tables(managym.WORLD_SETUP, records=False, decision_memory=False)


def token_joins(catalog: CatalogTables) -> dict[str, np.ndarray]:
    return {
        "record_token_keys": np.asarray(
            [packed(kind, value) for kind, value in catalog.vocabulary],
            dtype=np.int64,
        ),
        "record_token_rows": np.arange(1, len(catalog.vocabulary) + 1),
    }


def suffix_sum(counts: Tensor) -> Tensor:
    return counts.flip((-1,)).cumsum(dim=-1).flip((-1,))


def categorical(logits: Tensor, legal: Tensor) -> Tensor:
    """A dummy index keeps unused rows finite until the caller drops them."""
    legal = legal | (
        ~legal.any(dim=-1, keepdim=True)
        & (torch.arange(logits.shape[-1], device=logits.device) == 0)
    )
    return logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)


def chosen(logs: Tensor, index: Tensor) -> Tensor:
    return logs.gather(-1, index.unsqueeze(-1)).squeeze(-1)


def draw(logs: Tensor, generator: torch.Generator) -> Tensor:
    return torch.multinomial(logs.exp(), 1, generator=generator).squeeze(-1)


@dataclass(frozen=True, slots=True)
class KnownCards:
    pooled: Tensor
    size: Tensor
    basics: Tensor

    def over_steps(self) -> "KnownCards":
        """Broadcast each deck's evidence across its teacher-forced draw steps."""
        return KnownCards(
            self.pooled[:, None], self.size[:, None], self.basics[:, None]
        )


class DeckCompleter(nn.Module):
    """Encode format cards once in eval; decode in sorted order internally."""

    def __init__(
        self,
        fmt: Format,
        *,
        hidden_dim: int = 64,
        max_basics: int | None = None,
        dropout: float = 0.0,
        catalog: CatalogTables | None = None,
        sort_keys_by_card: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        cards = format_cards(fmt)
        self.format_identity = cards.format_identity
        self.keys = cards.keys
        self.basics = cards.basics
        self.sort_keys = completion_sort_keys(cards, sort_keys_by_card)
        self.order = completion_order(cards, self.sort_keys)
        self.inverse_order = np.argsort(self.order)
        self.nonbasics = len(self.keys) - int(self.basics.sum())
        self.max_basics = fmt.min_cards if max_basics is None else max_basics
        self.hidden_dim = hidden_dim
        self.catalog = completion_catalog() if catalog is None else catalog
        self.card_encoder = SemanticCardEncoder(self.catalog, hidden_dim)
        definition_rows = self.catalog.buffers["definition_rows"][
            cards.columns[self.order] + 1
        ]
        if (definition_rows <= 0).any():
            raise ValueError("the catalog has no program for a card in the deck format")
        self.programs = catalog_programs(
            self.catalog.buffers["tokens"],
            self.catalog.buffers["lengths"],
            definition_rows,
        )
        self.known_attention = nn.Linear(hidden_dim, 1, bias=False)
        self.context = nn.Sequential(
            nn.Linear(2 * hidden_dim + 6, 2 * hidden_dim),
            nn.LayerNorm(2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.basic_total = nn.Linear(hidden_dim, self.max_basics + 1)
        self.basic_count = nn.Linear(2 * hidden_dim, self.max_basics + 1)
        self.card_query = nn.Linear(hidden_dim, hidden_dim)
        self.next_query = nn.Linear(hidden_dim, hidden_dim)
        self.register_buffer("embedding_cache", None, persistent=False)
        self._cached_identity: str | None = None
        self._cache_versions: tuple[tuple[int, int, torch.dtype], ...] = ()
        self.register_load_state_dict_post_hook(self.clear_loaded_caches)

    def clear_loaded_caches(self, _module: nn.Module, _keys: object) -> None:
        self.embedding_cache = None
        self._cached_identity = None

    def refresh_caches(self) -> bool:
        """Invalidate cached inference state after weight changes, including optimizer steps."""
        weights = tuple(self.parameters())
        cacheable = not any(weight.is_inference() for weight in weights)
        versions = (
            tuple((id(weight), weight._version, weight.dtype) for weight in weights)
            if cacheable
            else ()
        )
        if not cacheable or versions != self._cache_versions:
            self.embedding_cache = None
            self._cached_identity = None
            self._cache_versions = versions
        return cacheable

    @property
    def identity(self) -> str:
        cacheable = self.refresh_caches()
        if self._cached_identity is not None:
            return self._cached_identity
        data = encode_safetensors(
            {
                **completer_parameters(self),
                "program_tokens": self.programs.tokens,
                "program_lengths": np.asarray(
                    self.programs.schedule.lengths, dtype=np.int64
                ),
                "order": self.order,
            },
            {
                "format": self.format_identity,
                "dtype": str(self.card_encoder.token_embedding.weight.dtype),
            },
        )
        identity = sha256(data).hexdigest()
        if cacheable:
            self._cached_identity = identity
        return identity

    def train(self, mode: bool = True) -> "DeckCompleter":
        self.embedding_cache = None
        super().train(mode)
        return self

    def embeddings(self) -> Tensor:
        cacheable = (
            not self.training and self.refresh_caches() and not torch.is_grad_enabled()
        )
        if self.embedding_cache is not None and (
            not torch.is_grad_enabled()
            or not self.card_encoder.token_embedding.weight.requires_grad
        ):
            return self.embedding_cache
        device = arrays.device_of(self)
        programs = arrays.on_device(self.programs, device)
        table = self.card_encoder.definitions(programs)
        embedded = table[programs.rows]
        if cacheable:
            self.embedding_cache = embedded
        return embedded

    def tensor_counts(self, counts: np.ndarray) -> Tensor:
        return arrays.from_numpy(counts[:, self.order], arrays.device_of(self)).long()

    def known_context(self, known: Tensor, embedding: Tensor) -> KnownCards:
        # Weight equal copies identically. A row with no known cards pools to zero.
        logits = self.known_attention(embedding).squeeze(-1) + known.float().log()
        size = known.sum(-1)
        has_known = size[:, None] > 0
        weights = torch.where(has_known, logits, 0).softmax(dim=-1) * has_known
        return KnownCards(weights @ embedding, size, known[:, self.nonbasics :].sum(-1))

    def query(
        self,
        known: KnownCards,
        picks: Tensor,
        total: Tensor,
        left: Tensor,
        basics_left: Tensor,
        stage: int,
    ) -> Tensor:
        scales = (
            torch.stack(
                (
                    total,
                    known.size.expand_as(left),
                    left,
                    known.basics.expand_as(left),
                    basics_left,
                    torch.full_like(left, stage * 20),
                ),
                dim=-1,
            ).to(known.pooled.dtype)
            / 40
        )
        return self.context(
            torch.cat((known.pooled.expand_as(picks), picks, scales), dim=-1)
        )

    def totals(
        self,
        context: KnownCards,
        remaining: Tensor,
        capacities: Tensor,
    ) -> tuple[Tensor, Tensor]:
        lower = (remaining - capacities[:, : self.nonbasics].sum(-1)).clamp_min(0)
        upper = torch.minimum(
            remaining, capacities[:, self.nonbasics :].sum(-1)
        ).clamp_max(self.max_basics)
        choices = torch.arange(self.max_basics + 1, device=remaining.device)
        logits = self.basic_total(
            self.query(
                context,
                torch.zeros_like(context.pooled),
                context.size + remaining,
                remaining,
                torch.zeros_like(remaining),
                0,
            )
        )
        legal = (choices >= lower[:, None]) & (choices <= upper[:, None])
        return categorical(logits, legal), legal

    def nonbasic_log_probs(
        self,
        context: KnownCards,
        embedding: Tensor,
        picks: Tensor,
        total: Tensor,
        left: Tensor,
        basics_left: Tensor,
        last: Tensor,
        copies_of_last: Tensor,
        capacities: Tensor,
        suffix: Tensor,
    ) -> Tensor:
        cards = torch.arange(self.nonbasics, device=embedding.device)
        spent = (last.unsqueeze(-1) == cards) * copies_of_last.unsqueeze(-1)
        legal = (
            (cards >= last.unsqueeze(-1))
            & (capacities > spent)
            & (suffix - spent >= left.unsqueeze(-1))
        )
        query = self.query(context, picks, total, left + basics_left, basics_left, 1)
        logits = self.card_query(query) @ embedding[: self.nonbasics].mT
        return categorical(logits, legal)

    def basic_log_probs(
        self,
        context: KnownCards,
        card: Tensor,
        picks: Tensor,
        total: Tensor,
        left: Tensor,
        cap: Tensor,
        later: Tensor,
    ) -> Tensor:
        lower = (left - later).clamp_min(0)
        upper = torch.minimum(left, cap)
        choices = torch.arange(self.max_basics + 1, device=card.device)
        query = self.query(context, picks, total, left, left, 2)
        logits = self.basic_count(torch.cat((query, card.expand_as(query)), dim=-1))
        return categorical(
            logits, (choices >= lower.unsqueeze(-1)) & (choices <= upper.unsqueeze(-1))
        )

    def forward(
        self,
        known: Tensor,
        residual: Tensor,
        capacities: Tensor,
        *,
        predict_next: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Teacher force [B,C] counts on the internal axis; return log multiset masses."""
        embedding = self.embeddings()
        context = self.known_context(known, embedding)
        remaining = residual.sum(-1)
        total = context.size + remaining
        n = self.nonbasics
        basics = residual[:, n:].sum(-1)
        steps = remaining - basics
        logs, valid = self.totals(context, remaining, capacities)
        select_basic = basics.clamp_max(self.max_basics)
        supported = (
            (residual <= capacities).all(-1)
            & (basics <= self.max_basics)
            & chosen(valid, select_basic)
        )
        log_mass = chosen(logs, select_basic)

        per_step = context.over_steps()
        if n and (step_count := int(steps.max())):
            time = torch.arange(step_count, device=embedding.device).expand(
                len(known), -1
            )
            targets = torch.searchsorted(
                residual[:, :n].cumsum(-1), time.contiguous(), right=True
            ).clamp_max(n - 1)
            live = time < steps[:, None]
            chosen_cards = embedding[targets] * live.unsqueeze(-1)
            previous_picks = chosen_cards.cumsum(dim=1) - chosen_cards
            prior = F.pad(targets[:, :-1], (1, 0))
            boundaries = torch.where(prior != targets, time, 0).cummax(dim=1).values
            copies = F.pad((time - boundaries + 1)[:, :-1], (1, 0))
            cap = capacities[:, :n]
            conditional = self.nonbasic_log_probs(
                per_step,
                embedding,
                previous_picks / (time.unsqueeze(-1) + 1).sqrt(),
                total[:, None].expand_as(time),
                (steps[:, None] - time).clamp_min(0),
                basics[:, None].expand_as(time),
                prior,
                copies,
                cap[:, None],
                suffix_sum(cap)[:, None],
            )
            log_mass = log_mass + torch.where(
                live, chosen(conditional, targets), 0
            ).sum(-1)

        if n < len(self.keys):
            cap = capacities[:, n:]
            basics_counts = residual[:, n:]
            left = suffix_sum(basics_counts)
            spent = remaining[:, None] - left
            cards = embedding[n:]
            picked_basics = basics_counts.unsqueeze(-1) * cards
            picks = (
                (residual[:, :n].to(embedding.dtype) @ embedding[:n])[:, None]
                + picked_basics.cumsum(dim=1)
                - picked_basics
            )
            conditional = self.basic_log_probs(
                per_step,
                cards,
                picks / (spent.unsqueeze(-1) + 1).sqrt(),
                total[:, None].expand_as(left),
                left,
                cap,
                suffix_sum(cap) - cap,
            )
            log_mass = log_mass + chosen(
                conditional, basics_counts.clamp_max(self.max_basics)
            ).sum(-1)

        next_logs = (
            self.next_log_probs(context, embedding, capacities)
            if predict_next
            else None
        )
        return log_mass.masked_fill(~supported, -torch.inf), next_logs

    def next_log_probs(
        self,
        context: KnownCards,
        embedding: Tensor,
        capacities: Tensor,
    ) -> Tensor:
        # The capacity maximum can be below the remaining size for a capped
        # format, so it stays a property of the mask, not a deck-size input.
        zero = torch.zeros_like(context.size)
        query = self.query(
            context, torch.zeros_like(context.pooled), context.size, zero, zero, 3
        )
        return categorical(self.next_query(query) @ embedding.mT, capacities > 0)

    @torch.inference_mode()
    def next_card(self, known: np.ndarray, capacities: np.ndarray) -> np.ndarray:
        embedding = self.embeddings()
        logs = self.next_log_probs(
            self.known_context(self.tensor_counts(known), embedding),
            embedding,
            self.tensor_counts(capacities),
        )
        return arrays.to_numpy(logs.double().exp())[:, self.inverse_order]

    @torch.inference_mode()
    def log_probability(
        self, known: np.ndarray, residual: np.ndarray, capacities: np.ndarray
    ) -> np.ndarray:
        logs, _ = self(
            self.tensor_counts(known),
            self.tensor_counts(residual),
            self.tensor_counts(capacities),
        )
        return arrays.to_numpy(logs)

    @torch.inference_mode()
    def sample(
        self,
        known: np.ndarray,
        remaining: np.ndarray,
        capacities: np.ndarray,
        *,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        device = arrays.device_of(self)
        generator = torch.Generator(device=device).manual_seed(seed)
        remaining_cards = arrays.from_numpy(remaining, device).long()
        cap = self.tensor_counts(capacities)
        embedding = self.embeddings()
        context = self.known_context(self.tensor_counts(known), embedding)
        total = context.size + remaining_cards
        logs, legal = self.totals(context, remaining_cards, cap)
        if not legal.any(-1).all():
            raise ValueError("deck completer cannot complete the main deck")
        basics = draw(logs, generator)
        mass = chosen(logs, basics)
        steps = remaining_cards - basics
        picks = torch.zeros_like(cap)
        running = torch.zeros_like(context.pooled)
        last = torch.zeros_like(steps)
        copies = torch.zeros_like(steps)
        suffix = suffix_sum(cap[:, : self.nonbasics])
        for t in range(int(steps.max())):
            left = (steps - t).clamp_min(0)
            live = left > 0
            logs = self.nonbasic_log_probs(
                context,
                embedding,
                running / (t + 1) ** 0.5,
                total,
                left,
                basics,
                last,
                copies,
                cap[:, : self.nonbasics],
                suffix,
            )
            card = draw(logs, generator)
            mass += torch.where(live, chosen(logs, card), 0)
            picks.scatter_add_(1, card[:, None], live.long()[:, None])
            running += embedding[card] * live[:, None]
            copies = torch.where(card == last, copies + 1, 1)
            last = card
        left = basics
        suffix = suffix_sum(cap)
        for i in range(self.nonbasics, len(self.keys)):
            logs = self.basic_log_probs(
                context,
                embedding[i],
                running / (remaining_cards - left + 1).sqrt()[:, None],
                total,
                left,
                cap[:, i],
                suffix[:, i] - cap[:, i],
            )
            copies = draw(logs, generator)
            mass += chosen(logs, copies)
            picks[:, i] = copies
            running += embedding[i] * copies[:, None]
            left = left - copies
        return arrays.to_numpy(picks)[:, self.inverse_order], arrays.to_numpy(mass)


def frozen_deck_completer(
    fmt: Format,
    encoder: SemanticCardEncoder,
    *,
    max_basics: int | None = None,
    dropout: float = 0.0,
) -> DeckCompleter:
    """Reuse an admitted policy's exact card programs and token/GRU weights."""
    catalog = completion_catalog()
    if encoder.token_vocabulary != catalog.vocabulary:
        raise ValueError("frozen deck encoder must be bound to the running catalog")
    # Bound policy programs can reference retired token rows past the current
    # vocabulary. Keep the whole embedding table and the bound program bytes.
    model = DeckCompleter(
        fmt,
        hidden_dim=encoder.token_embedding.embedding_dim,
        max_basics=max_basics,
        dropout=dropout,
        catalog=replace(
            catalog,
            buffers={
                key: arrays.to_numpy(getattr(encoder, key)).copy()
                for key in catalog.buffers
            },
            embedding_rows=encoder.token_embedding.num_embeddings,
        ),
    )
    model.card_encoder.token_embedding.load_state_dict(
        encoder.token_embedding.state_dict()
    )
    model.card_encoder.encoder.load_state_dict(encoder.encoder.state_dict())
    return model


def deck_completer_metadata(
    model: DeckCompleter,
    *,
    corpus_digest: str,
    encoder_arm: str,
    data_path: str,
    seed: int,
    fit_metrics: dict[str, float],
) -> DeckCompleterMetadata:
    return DeckCompleterMetadata(
        keys=tuple(model.keys[i] for i in model.order),
        basics=tuple(bool(model.basics[i]) for i in model.order),
        sort_keys=tuple(model.sort_keys[i] for i in model.order),
        format_identity=model.format_identity,
        corpus_digest=corpus_digest,
        hidden_dim=model.hidden_dim,
        max_basics=model.max_basics,
        encoder_arm=encoder_arm,
        data_path=data_path,
        seed=seed,
        fit_metrics=fit_metrics,
        definition_keys=tuple(writer_catalog()["definition_keys"]),
    )


def completer_parameters(model: DeckCompleter) -> dict[str, np.ndarray]:
    return {key: arrays.to_numpy(value) for key, value in model.named_parameters()}


def save_deck_completer(
    completer: DeckCompleter, path: Path, metadata: DeckCompleterMetadata
) -> None:
    """Atomically write weights with metadata describing this model's bound axis."""
    expected = deck_completer_metadata(
        completer,
        corpus_digest=metadata.corpus_digest,
        encoder_arm=metadata.encoder_arm,
        data_path=metadata.data_path,
        seed=metadata.seed,
        fit_metrics=metadata.fit_metrics,
    )
    if metadata != expected:
        raise ValueError("deck completer metadata does not match the bound model")
    parts = safetensor_parts(
        {
            **completer_parameters(completer),
            **token_joins(completer.catalog),
            **{key: completer.catalog.buffers[key] for key in ("tokens", "lengths")},
        },
        {
            "format": FORMAT,
            "completion": expected.model_dump_json(),
        },
    )
    with atomic_output(path) as output:
        output.writelines(parts)


@torch.inference_mode(False)
def load_deck_completer(path: Path, fmt: Format) -> DeckCompleter:
    """Keep writer programs by key and encode new format cards with bound tokens."""
    data = path.read_bytes()
    parameters, header = decode_safetensors(data)
    metadata = parse_deck_completer_metadata(header)
    catalog = completion_catalog()
    now = writer_catalog()["definition_keys"]
    cards = format_cards(fmt)
    current_basics = dict(zip(cards.keys, cards.basics, strict=True))
    if any(
        key in current_basics and current_basics[key] != basic
        for key, basic in zip(metadata.keys, metadata.basics, strict=True)
    ):
        raise ValueError("deck completer basic-land classification changed")
    token_param = "card_encoder.token_embedding.weight"
    joins = token_joins(catalog)
    old = {key: parameters.pop(key) for key in ("tokens", "lengths", *joins)}
    buffers = {**catalog.buffers, **joins}
    definitions = metadata.definition_keys
    if len(definitions) != len(old["tokens"]):
        raise ValueError("writer catalog does not identify each stored program")
    current_rows = {key: i for i, key in enumerate(now)}

    def reference(value: int) -> int:
        if value >= len(definitions) or definitions[value] not in current_rows:
            raise ValueError(f"missing referenced definition for writer row {value}")
        return current_rows[definitions[value]]

    programs = [
        (i, current_rows[key])
        for i, key in enumerate(definitions)
        if key in current_rows
    ]
    weights, _ = rebind_program_tokens(
        parameters[token_param],
        old,
        buffers,
        catalog.embedding_rows,
        programs,
        reference,
    )
    parameters[token_param] = weights
    bound = replace(
        catalog,
        buffers={key: buffers[key] for key in catalog.buffers},
        embedding_rows=len(weights),
    )
    model = DeckCompleter(
        fmt,
        hidden_dim=metadata.hidden_dim,
        max_basics=metadata.max_basics,
        catalog=bound,
        sort_keys_by_card=dict(zip(metadata.keys, metadata.sort_keys, strict=True)),
    )
    model.load_state_dict(
        {
            **{key: value for key, value in model.named_buffers()},
            **{key: torch.from_numpy(value) for key, value in parameters.items()},
        }
    )
    model.refresh_caches()
    model._cached_identity = sha256(data).hexdigest()
    return model.eval()
