from __future__ import annotations

import math

import pytest

from manabot.sim.action.structured import (
    PolicyScores,
    RaggedPolicyDecoder,
    SeededSemanticScorer,
    StructuredPolicyError,
    flatten_projection,
)


def _candidate(candidate_id: int) -> dict[str, object]:
    return {
        "id": candidate_id,
        "value": {"kind": "subject", "subject": {"kind": "player", "id": 0}},
        "label": f"candidate-{candidate_id}",
        "help": None,
        "preview": None,
    }


def _projection(count: int, minimum: int = 1, maximum: int = 1) -> dict[str, object]:
    return {
        "actor": 0,
        "kind": "priority",
        "offers": [
            {
                "id": 7,
                "actor": 0,
                "verb": "cast",
                "source": None,
                "label": "fixture",
                "help": None,
                "choices": [
                    {
                        "kind": "select",
                        "role": 3,
                        "label": "target",
                        "candidates": {
                            "id": 1,
                            "depends_on": [],
                            "initial": [_candidate(i) for i in range(count)],
                        },
                        "min": minimum,
                        "max": maximum,
                        "ordered": False,
                        "distinct": True,
                    }
                ],
                "confirm_label": "choose",
            }
        ],
    }


def test_decoder_consumes_35_candidates_without_a_fixed_width() -> None:
    batch = flatten_projection(_projection(35))
    scores = SeededSemanticScorer(189).score(batch, 4)
    submission = RaggedPolicyDecoder().decode(batch, scores)

    assert batch.max_candidate_count == 35
    assert batch.max_legal_branches == 35
    assert len(submission.answers[0]["candidates"]) == 1
    assert submission.answers[0]["candidates"][0] in range(35)


def test_six_attacker_rows_represent_all_64_subsets_without_enumeration() -> None:
    batch = flatten_projection(_projection(6, minimum=0, maximum=6))
    scores = PolicyScores(offer_scores=(1.0,), candidate_scores=(-1, 1, -1, 1, -1, 1))
    submission = RaggedPolicyDecoder().decode(batch, scores)

    assert len(batch.candidates) == 6
    assert batch.max_legal_branches == 64
    assert submission.answers == (
        {"kind": "candidates", "role": 3, "candidates": [1, 3, 5]},
    )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda projection: projection.update(offers=[]), "at least one offer"),
        (
            lambda projection: projection["offers"].append(projection["offers"][0]),
            "duplicate offer",
        ),
        (
            lambda projection: projection["offers"][0]["choices"][0][
                "candidates"
            ].update(depends_on=[3]),
            "dependencies",
        ),
    ],
)
def test_projection_validation_fails_closed(mutate, message: str) -> None:
    projection = _projection(2)
    mutate(projection)
    with pytest.raises(StructuredPolicyError, match=message):
        flatten_projection(projection)


def test_decoder_rejects_misaligned_and_nonfinite_scores() -> None:
    batch = flatten_projection(_projection(2))
    decoder = RaggedPolicyDecoder()

    with pytest.raises(StructuredPolicyError, match="candidate score count"):
        decoder.decode(batch, PolicyScores((0.0,), (0.0,)))
    with pytest.raises(StructuredPolicyError, match="finite"):
        decoder.decode(batch, PolicyScores((0.0,), (0.0, math.nan)))
