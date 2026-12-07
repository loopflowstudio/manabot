"""Checkout-only capture of exact Academy transitions and engine checkpoints."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import managym
from managym._managym import _decision_digest
from managym.academy.server import DecisionContext, GameSession
from managym.academy.trace import TraceEvent
from managym.bots import BotDecision, BotPolicy
from managym.enums import EventTypeEnum
from managym.experience_projection import (
    enum_name,
    object_records,
    observation_definition_id,
    observation_object_id,
)


@dataclass(frozen=True)
class AuthorityTransition:
    """Authority-private evidence for one exact engine transition."""

    actor: int
    source: str | None
    automatic: bool
    from_revision: int
    to_revision: int
    action_space: str
    legal_action_count: int
    offer_count: int
    prompt_id: int | None
    offer: dict[str, Any] | None
    command: dict[str, Any] | None
    state_before: str
    state_after: str
    semantic_events: list[dict[str, Any]]
    presentation_events: list[dict[str, Any]]
    viewer_presentation_events: tuple[list[dict[str, Any]], list[dict[str, Any]]]
    encountered_definitions: list[str]


@cache
def definition_keys() -> dict[int, str]:
    pool = managym.content_pool(managym.WORLD_SETUP)
    return {
        int(row["card_def_id"]): row["key"] or row["registry_name"]
        for row in pool["definitions"]
    }


def definition_key(identity: int) -> str:
    if identity in (-1, 2**32 - 1):
        return "<anonymous>"
    return definition_keys()[identity]


def _definition_ids_by_object(obs: managym.Observation) -> dict[int, int]:
    """Resolve live card, permanent, and stack identities to typed definitions."""

    result = {
        observation_object_id(card): observation_definition_id(card)
        for card in object_records(obs)
    }
    for permanent in (*obs.agent_permanents, *obs.opponent_permanents):
        if permanent.object_id is not None:
            result[int(permanent.id)] = int(permanent.registry_key)
    for stack_object in obs.stack_objects:
        result[int(stack_object.stack_object_id)] = int(
            stack_object.source_card_registry_key
        )
    return result


def _semantic_event_payload(
    event: managym.EventData,
    definition_ids: dict[int, int],
) -> dict[str, Any]:
    payload = {
        "event_type": enum_name(EventTypeEnum, event.event_type),
        "source_incarnation": int(event.source_incarnation),
        "target_incarnation": int(event.target_incarnation),
        "amount": int(event.amount),
        "controller_id": int(event.controller_id),
        "from_zone": int(event.from_zone),
        "to_zone": int(event.to_zone),
    }
    related_definitions: set[str] = set()
    for side, kind, identity in (
        ("source", event.source_kind, int(event.source_id)),
        ("target", event.target_kind, int(event.target_id)),
    ):
        payload[f"{side}_kind"] = int(kind)
        payload[f"{side}_id"] = identity
        if kind == managym.EventEntityKindEnum.DEFINITION:
            key = definition_key(identity)
            payload[f"{side}_id"] = key
            related_definitions.add(key)
        elif (
            kind
            in (
                managym.EventEntityKindEnum.CARD,
                managym.EventEntityKindEnum.PERMANENT,
                managym.EventEntityKindEnum.OBJECT,
            )
            and identity in definition_ids
        ):
            related_definitions.add(definition_key(definition_ids[identity]))
    payload["definitions"] = sorted(related_definitions)
    return payload


def semantic_event_payloads(
    before: managym.Observation, after: managym.Observation
) -> list[dict[str, Any]]:
    definitions = {
        **_definition_ids_by_object(before),
        **_definition_ids_by_object(after),
    }
    return [
        _semantic_event_payload(event, definitions) for event in after.recent_events
    ]


def _encountered_definitions(
    before: managym.Observation,
    after: managym.Observation,
    action: dict[str, Any],
    semantic_events: list[dict[str, Any]],
) -> list[str]:
    before_ids = _definition_ids_by_object(before)
    after_ids = _definition_ids_by_object(after)
    identities = {
        int(identity)
        for identity in action.get("focus", [])
        if isinstance(identity, int)
    }
    definitions = {
        mapping[identity]
        for mapping in (before_ids, after_ids)
        for identity in identities
        if identity in mapping
    }
    definitions.update(
        int(stack_object.source_card_registry_key)
        for stack_object in [*before.stack_objects, *after.stack_objects]
    )

    before_taps: dict[int, tuple[int, bool]] = {}
    after_taps: dict[int, tuple[int, bool]] = {}
    for observation, target in ((before, before_taps), (after, after_taps)):
        for permanent in (
            *observation.agent_permanents,
            *observation.opponent_permanents,
        ):
            if permanent.object_id is not None:
                target[int(permanent.id)] = (
                    int(permanent.registry_key),
                    bool(permanent.tapped),
                )
    for identity, (definition_id, was_tapped) in before_taps.items():
        current = after_taps.get(identity)
        if current is not None and not was_tapped and current[1]:
            definitions.add(definition_id)
    return sorted(
        {definition_key(identity) for identity in definitions}
        | {key for event in semantic_events for key in event["definitions"]}
    )


class ConformanceGameSession(GameSession):
    """Capture transition evidence and roots for deliberate decisions."""

    def __init__(
        self,
        trace_dir: Path,
        *,
        id_factory: Callable[[str], str] | None = None,
        clock: Callable[[], str] | None = None,
        villain_offer_policy: Callable[[DecisionContext], int] | None = None,
    ) -> None:
        super().__init__(
            trace_dir,
            id_factory=id_factory,
            clock=clock,
            villain_offer_policy=villain_offer_policy,
        )
        self.checkpoints: list[managym.Env] = []
        self.authority_transitions: list[AuthorityTransition] = []
        # Preserve the keys in the frozen authored match receipt.
        self.authority_fallback_counters = dict.fromkeys(
            (
                "legacy_fixed_action",
                "card_name_dispatch",
                "candidate_cap",
                "client_legality",
            ),
            0,
        )

    def checkpoint_roots(self) -> list[managym.Env]:
        """The opening root and the root after each deliberate Command."""
        assert self.env is not None
        return [*self.checkpoints, self.env]

    def _observe_step(
        self, env_before: managym.Env, context: DecisionContext
    ) -> Callable[[TraceEvent], None]:
        assert self.obs is not None and self.trace is not None
        before = self.obs
        state_before = _decision_digest(env_before)
        root = env_before.clone_env()
        tracks = self.trace.presentation_tracks
        first = (len(tracks["0"]), len(tracks["1"]))

        def committed(event: TraceEvent) -> None:
            assert self.env is not None and self.obs is not None
            after = self.obs
            decision = event.decision
            command = decision["command"] if decision is not None else None
            offer = (
                next(
                    offer
                    for offer in context.offers
                    if offer["id"] == command["offer_id"]
                )
                if command is not None
                else None
            )
            semantic_events = semantic_event_payloads(before, after)
            presentation = (
                deepcopy(tracks["0"][first[0] :]),
                deepcopy(tracks["1"][first[1] :]),
            )
            if decision is not None:
                self.checkpoints.append(root)
            self.authority_transitions.append(
                AuthorityTransition(
                    actor=context.viewer,
                    source=decision["source"] if decision is not None else "auto",
                    automatic=event.auto,
                    from_revision=context.revision,
                    to_revision=self.revision,
                    action_space=context.action_space,
                    legal_action_count=len(event.actions),
                    offer_count=len(context.offers),
                    prompt_id=context.prompt_id,
                    offer=deepcopy(offer),
                    command=deepcopy(command),
                    state_before=state_before,
                    state_after=_decision_digest(self.env),
                    semantic_events=semantic_events,
                    presentation_events=presentation[self.human_seat],
                    viewer_presentation_events=presentation,
                    encountered_definitions=_encountered_definitions(
                        before, after, event.actions[event.action], semantic_events
                    ),
                )
            )

        return committed

    def _choose_bot(self, policy: BotPolicy) -> BotDecision | None:
        self.authority_fallback_counters["legacy_fixed_action"] += 1
        return super()._choose_bot(policy)

    def release(self) -> None:
        try:
            super().release()
        finally:
            self.checkpoints.clear()
            self.authority_transitions.clear()
            for name in self.authority_fallback_counters:
                self.authority_fallback_counters[name] = 0
