"""Architecture settings for the private Scene input family."""

from dataclasses import dataclass
from typing import ClassVar, Literal

type Encoder = Literal["transformer", "gru", "separate-gru"]
type Backbone = Literal["layernorm_relu", "rmsnorm_swiglu"]
DEFAULT_ENCODER: Encoder = "transformer"


@dataclass(frozen=True)
class SceneConfig:
    width: int
    heads: int
    depth: int
    encoder: Encoder = DEFAULT_ENCODER
    card_frames: bool = False
    program_depth: int = 2
    mlp_mult: int | None = None
    backbone: Backbone = "layernorm_relu"
    value_kind: ClassVar[Literal["scalar"]] = "scalar"

    def __post_init__(self) -> None:
        if self.width < 1 or self.heads < 1 or self.width % self.heads:
            raise ValueError(
                "Scene width and heads must be positive and width divisible by heads"
            )
        if self.depth < 0:
            raise ValueError("Scene depth must be nonnegative")
        if self.encoder not in ("transformer", "gru", "separate-gru"):
            raise ValueError(f"unknown Scene program encoder {self.encoder!r}")
        if self.program_depth < 1:
            raise ValueError("Scene program_depth must be positive")
        if self.encoder != "transformer" and self.program_depth != 2:
            raise ValueError("Scene program_depth can only change for the Transformer")
        if self.mlp_mult is not None and self.mlp_mult < 1:
            raise ValueError("Scene mlp_mult must be positive")
        if self.backbone not in ("layernorm_relu", "rmsnorm_swiglu"):
            raise ValueError(f"unknown Scene backbone {self.backbone!r}")
        if self.encoder == "transformer" and (self.width // self.heads) % 2:
            raise ValueError("Scene program Transformer requires an even head width")

    @property
    def uses_swiglu(self) -> bool:
        return self.backbone == "rmsnorm_swiglu"

    @property
    def feedforward_dim(self) -> int:
        mult = self.heads if self.mlp_mult is None else self.mlp_mult
        return self._feedforward_dim(mult)

    @property
    def program_feedforward_dim(self) -> int:
        return self._feedforward_dim(2)

    def _feedforward_dim(self, mult: int) -> int:
        relu_dim = mult * self.width
        if not self.uses_swiglu:
            return relu_dim
        # Match the two ReLU matrices with three SwiGLU matrices, to 64-wide tiles.
        return max(64, ((2 * relu_dim // 3 + 32) // 64) * 64)
