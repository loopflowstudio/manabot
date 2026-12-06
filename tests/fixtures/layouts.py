"""Explicit inference layouts for tests that pin row extents and routes."""

from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import AttentionLayout, FactLayout
from manabot.policy.protocol import BackendName


def layout(
    *,
    bucketed: bool = False,
    live_tokens: bool = False,
    attention_on: bool = True,
    backend: BackendName = "torch",
    device: str = "cpu",
) -> InferenceLayout:
    """The routes a backend and device take for this choice of extents and attention.

    Unlike `InferenceLayout.fastest`, every combination is available, so tests
    can pin layouts the table does not choose (live tokens off CUDA).
    """
    attention: AttentionLayout
    facts: FactLayout
    if backend == "mlx":
        attention = "live_tokens" if live_tokens and attention_on else "used_columns"
        return InferenceLayout(
            bucketed, attention, "padded" if bucketed else "used_columns"
        )
    if not attention_on:
        attention = "padded"
    elif live_tokens:
        attention = "live_tokens"
    elif device == "cpu":
        attention = "used_columns"
    elif device == "mps":
        attention = "bucketed_columns"
    else:
        attention = "padded"
    if device == "mps":
        facts = "bucketed_live_rows"
    elif device == "cpu" and not bucketed:
        facts = "used_columns"
    else:
        facts = "padded"
    return InferenceLayout(bucketed, attention, facts)
