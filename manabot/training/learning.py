"""Validated learning rules and schedules shared by recipes and updates."""

import math
from typing import Literal

from pydantic import Field, model_validator

from manabot.infra.config import (
    BF16_MIN_HIDDEN_DIM,
    ModelConfig,
    cuda_bf16_model_supported,
)
from manabot.infra.schema import Strict
from manabot.policy.credit_clock import Clock

BatchClosure = Literal["exact-quota", "complete-games"]


class Schedule(Strict):
    initial: float = Field(ge=0)
    decay: float = Field(default=0, ge=0)
    power: float = Field(default=1, ge=0)

    def at(self, progress: float) -> float:
        return (
            self.initial
            * (1 + self.decay * min(1.0, max(0.0, progress))) ** -self.power
        )


class Learning(Strict):
    """PPO settings. Schedules read `update / horizon`, clamped at 1.

    Live self-play requires the horizon, so extending a run's target leaves
    earlier rates unchanged. Historical settings may omit the horizon.
    """

    horizon: int | None = Field(default=None, ge=1, strict=True)
    gradient: Literal["ppo"] = "ppo"
    gamma: float = Field(default=1, ge=0, le=1)
    policy_lambda: float = Field(default=0.95, ge=0, le=1)
    value_lambda: float = Field(default=1, ge=0, le=1)
    filter_kind: Literal["top_count", "quantile"] = "top_count"
    filter_scope: Literal["actor_critic", "actor"] = "actor_critic"
    retained_fraction: float = Field(default=0.5, gt=0, le=1)
    root_actor_weight: float = Field(default=1.0, ge=0)
    min_advantage: float = Field(default=0, ge=0)
    reference: Literal["uniform", "action_type_uniform"] = "uniform"
    learning_rate: Schedule = Schedule(initial=2.5e-4, decay=9)
    tau: Schedule = Schedule(initial=0.01, decay=9)
    collection_kl: float = Field(default=0.1, ge=0)
    clip: float = Field(default=0.1, gt=0)
    value_weight: float = Field(default=0.5, ge=0)
    max_grad_norm: float = Field(default=0.5, gt=0)
    epochs: int = Field(default=4, ge=1)
    minibatches: int = Field(default=4, ge=1)
    ema: float | None = Field(default=None, ge=0, lt=1)
    ema_warmup: bool = False


class IterationSchedule(Strict):
    """Map a declared run horizon onto a reference iteration schedule.

    Both endpoints are preserved. A one-step run uses the initial rate. The
    mapping is deterministic in completed updates, never elapsed wall time;
    continuation must retain the original horizon rather than start a new one.
    """

    steps: int = Field(ge=1, strict=True)
    reference_steps: int = Field(default=10_000, ge=2, strict=True)

    def at(self, iteration: int) -> float:
        if iteration < 1:
            raise ValueError("iteration must be positive")
        if self.steps == 1:
            return 1.0
        progress = min(1.0, (iteration - 1) / (self.steps - 1))
        return 1 + progress * (self.reference_steps - 1)


class LearnerDecisionSchedule(Strict):
    """Map completed learner decisions onto the method's reference curve.

    Position is sampled before collection/update, so a complete game batch uses
    one rate. A run started from pretrained weights begins at zero; a resumed
    run retains its absolute decision count. Passing the endpoint holds the
    final rate.
    """

    transitions: int = Field(ge=1, strict=True)
    reference_steps: int = Field(default=10_000, ge=2, strict=True)

    def at(self, completed: int) -> float:
        if completed < 0:
            raise ValueError("completed learner transitions must be nonnegative")
        return 1 + min(1.0, completed / self.transitions) * (self.reference_steps - 1)


class Kickstart(Strict):
    """Decaying teacher distillation toward a frozen published checkpoint.

    Policy distillation adds `policy_weight * scale * KL(pi_teacher || pi_student)`
    (Schmitt et al., 2018); optional value distillation adds `value_weight * scale`
    times the critic loss against teacher value predictions. The scale decays
    monotonically from 1 to exact 0 over `fade_updates` (1-based updates) or
    `fade_transitions` (completed learner decisions). Once zero, teacher
    inference stops completely and training continues as pure self-play.
    """

    policy_weight: float = Field(default=0.0, ge=0)
    value_weight: float = Field(default=0.0, ge=0)
    schedule: Literal["linear", "cosine"] = "linear"
    fade_updates: int | None = Field(default=None, ge=1, strict=True)
    fade_transitions: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode="after")
    def valid_fade_horizon(self) -> "Kickstart":
        if (self.fade_updates is None) == (self.fade_transitions is None):
            raise ValueError("choose exactly one of fade_updates or fade_transitions")
        return self

    def scale(self, iteration: int, *, learner_transitions: int | None = None) -> float:
        """Decay multiplier in [0, 1] at the start of `iteration`; exact 0 once faded."""
        if iteration < 1:
            raise ValueError("kickstart iteration must be positive")
        if self.fade_transitions is not None:
            if learner_transitions is None or learner_transitions < 0:
                raise ValueError(
                    "kickstart fade_transitions requires nonnegative learner_transitions"
                )
            progress = min(1.0, learner_transitions / self.fade_transitions)
        else:
            assert self.fade_updates is not None
            progress = min(1.0, (iteration - 1) / self.fade_updates)
        if progress >= 1.0:
            return 0.0
        if self.schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0 - progress

    def weights(
        self, iteration: int, *, learner_transitions: int | None = None
    ) -> tuple[float, float]:
        """Active `(policy_weight, value_weight)` at the start of `iteration`."""
        factor = self.scale(iteration, learner_transitions=learner_transitions)
        return (self.policy_weight * factor, self.value_weight * factor)


class DampedPolicyLearning(Strict):
    """Unnormalized clipped policy update with reverse-KL regularization.

    Iteration schedules, default one epoch and no advantage normalization belong to
    this method, rather than inheriting the PPO control's elapsed-time recipe.
    Setting `epochs > 1` repeats passes over the admitted rollout under the same
    collection-policy KL and clipping guards.
    """

    gradient: Literal["damped_policy"]
    policy_lambda: float = Field(default=0.5, ge=0, le=1)
    value_lambda: float = Field(default=0.8, ge=0, le=1)
    policy_lambda_clock: Clock = "decision"
    value_lambda_clock: Clock = "decision"
    selection_lambda: float | None = Field(default=None, ge=0, le=1)
    selection_lambda_clock: Clock | None = None
    advantage_scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    filter_kind: Literal["quantile", "top_count"] = "quantile"
    filter_scope: Literal["actor_critic", "actor"] = "actor_critic"
    filter_stratify: Literal["none", "action_type"] = "none"
    advantage_quantile: float = Field(default=0.75, ge=0, le=1)
    root_actor_weight: float = Field(default=1.0, ge=0)
    min_advantage: float = Field(default=0.01, ge=0)
    reference: Literal["uniform", "action_type_uniform"] = "action_type_uniform"
    clip: float = Field(default=0.2, gt=0, lt=1)
    collection_kl: float = Field(default=0.1, ge=0)
    reference_forward_kl: float = Field(default=0, ge=0)
    # Optional penalty on the legal policy log-partition. WDL logits are excluded.
    logit_z_loss: float = Field(default=1e-4, ge=0, allow_inf_nan=False)
    kickstart: Kickstart | None = None
    learning_rate_scale: float = Field(default=0.5, gt=0)
    learning_rate_power: float = Field(default=1.1, ge=0)
    learning_rate_min: float = Field(default=5e-6, gt=0)
    learning_rate_max: float = Field(default=1e-4, gt=0)
    warmup_updates: int = Field(default=0, ge=0, strict=True)
    tau_scale: float = Field(default=0.05, ge=0)
    tau_power: float = Field(default=0.3, ge=0)
    max_grad_norm: float = Field(default=0.267, gt=0)
    max_log_ratio: float | None = Field(default=None, gt=0)
    minibatch_rows: int | None = Field(default=None, ge=1, strict=True)
    epochs: int = Field(default=1, ge=1)
    ema: float | None = Field(default=0.999, ge=0, lt=1)
    ema_warmup: bool = False
    iteration_schedule: IterationSchedule | None = None
    decision_schedule: LearnerDecisionSchedule | None = None

    @model_validator(mode="after")
    def valid_selection_trace(self) -> "DampedPolicyLearning":
        if (self.selection_lambda is None) != (self.selection_lambda_clock is None):
            raise ValueError("set selection_lambda and selection_lambda_clock together")
        return self

    @model_validator(mode="after")
    def valid_learning_rate_bounds(self) -> "DampedPolicyLearning":
        if self.learning_rate_min > self.learning_rate_max:
            raise ValueError("learning rate minimum exceeds maximum")
        if self.iteration_schedule is not None and self.decision_schedule is not None:
            raise ValueError("choose an iteration or learner-decision schedule")
        return self

    def rates(
        self, iteration: int, *, learner_transitions: int | None = None
    ) -> tuple[float, float]:
        """Rates at the start of an update, including skipped optimizer work.

        `iteration` is the one-based collection/update iteration. A decision
        schedule reads `learner_transitions`, the decisions learned before it.
        Warmup scales the clamped rate using the absolute update number.
        """
        if iteration < 1:
            raise ValueError("Damped policy iteration must be positive")
        if self.decision_schedule is not None:
            if learner_transitions is None:
                raise ValueError(
                    "learner-decision schedule requires completed transitions"
                )
            position = self.decision_schedule.at(learner_transitions)
        else:
            position = (
                self.iteration_schedule.at(iteration)
                if self.iteration_schedule is not None
                else iteration
            )
        rate = self.learning_rate_scale / position**self.learning_rate_power
        rate = min(self.learning_rate_max, max(self.learning_rate_min, rate))
        if iteration <= self.warmup_updates:
            rate *= (iteration - 1) / self.warmup_updates
        return rate, self.tau_scale / position**self.tau_power


# float32 is exact single precision. tf32 lets CUDA matmul and cuDNN use TF32
# tensor cores; bf16 autocasts policy forwards to bfloat16 on CUDA or MPS
# (manabot.backends.torch.learner).
Precision = Literal["float32", "tf32", "bf16"]
TrainingDevice = Literal["cpu", "mps", "cuda"]
TrainingBackend = Literal["torch", "mlx"]


def recommended_training_precision(
    device: TrainingDevice,
    model: ModelConfig,
    *,
    backend: TrainingBackend = "torch",
) -> Precision:
    """Choose training precision from backend, device family, and model shape.

    Never selects `"tf32"` (always explicit) and returns `"float32"` on CPU so
    `SelfPlay.valid_settings` accepts it. Raises `ValueError` for invalid
    backend/device pairs such as `backend="mlx", device="cuda"`.
    """
    if backend not in ("torch", "mlx"):
        raise ValueError(f"unsupported training backend: {backend!r}")
    if device not in ("cpu", "mps", "cuda"):
        raise ValueError(f"unsupported training device: {device!r}")
    if backend == "mlx":
        if device == "cuda":
            raise ValueError("MLX training does not support CUDA")
        if device == "mps" and model.hidden_dim >= BF16_MIN_HIDDEN_DIM:
            return "bf16"
        return "float32"
    if device == "cuda" and cuda_bf16_model_supported(model):
        return "bf16"
    return "float32"
