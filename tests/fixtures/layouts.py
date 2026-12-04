"""Explicit inference layouts for tests that pin row extents and routes."""

from manabot.policy.inference import InferenceLayout, device_layout
from manabot.policy.protocol import BackendName


def layout(
    *,
    bucketed: bool = False,
    live_tokens: bool = False,
    attention_on: bool = True,
    backend: BackendName = "torch",
    device: str = "cpu",
) -> InferenceLayout:
    """The routes `device_layout` resolves for this choice of extents and attention."""
    attention, facts = device_layout(
        backend,
        device,
        attention_on=attention_on,
        bucketed=bucketed,
        live_tokens=live_tokens,
    )
    return InferenceLayout(bucketed, attention, facts)
