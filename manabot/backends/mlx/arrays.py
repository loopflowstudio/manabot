"""Device, dtype and NumPy conversion for MLX evaluation."""

import mlx.core as mx
import numpy as np

from manabot.infra.config import BF16_MIN_HIDDEN_DIM
from manabot.policy.protocol import Precision


def mlx_device(name: str) -> mx.DeviceType:
    if name == "cpu":
        return mx.cpu
    if name in {"mps", "gpu"}:
        return mx.gpu
    if name == "cuda":
        raise ValueError("MLX does not support CUDA")
    raise ValueError(f"MLX does not support device {name!r}")


def precision_dtype(precision: Precision) -> mx.Dtype:
    """The dtype for fixed weights and floating activations."""
    dtypes = {"float32": mx.float32, "bfloat16": mx.bfloat16}
    try:
        return dtypes[precision]
    except KeyError as error:
        raise ValueError(
            f"unsupported MLX precision: {precision!r}; expected one of "
            f"{', '.join(dtypes)}"
        ) from error


def default_precision(hidden_dim: int) -> Precision:
    """Default for unconfigured policies, bfloat16 from `BF16_MIN_HIDDEN_DIM`.

    The evaluation CLI selects its precision through `manabot.eval.agent_loader`.
    """
    return "bfloat16" if hidden_dim >= BF16_MIN_HIDDEN_DIM else "float32"


def to_numpy(array: mx.array) -> np.ndarray:
    if array.dtype == mx.bfloat16:
        array = array.astype(mx.float32)
    return np.array(array)
