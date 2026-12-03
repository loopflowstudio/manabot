"""Architecture settings for the private Scene input family."""

from dataclasses import dataclass
from typing import ClassVar, Literal

type Encoder = Literal["transformer", "gru", "separate-gru"]


@dataclass(frozen=True)
class SceneConfig:
    width: int
    heads: int
    depth: int
    encoder: Encoder
    identity_dropout: float
    value_kind: ClassVar[Literal["scalar"]] = "scalar"
