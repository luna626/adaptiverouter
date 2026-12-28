"""Built-in composable early-stopping policies."""

from __future__ import annotations

from collections.abc import Sequence

from adaptiverouter.config import StoppingConfig
from adaptiverouter.judges.agreement import compute_answer_agreement
from adaptiverouter.stopping.base import EarlyStoppingPolicy
from adaptiverouter.types import RoutingState, StopDecision


class ScoreThresholdStopping:
    """Stops once max_j(s_{l,j}) > score_threshold (Equation 18) or max_layers is reached."""

    def __init__(self, *, score_threshold: float = 0.86, min_layers: int = 1) -> None:
        self.score_threshold = score_threshold
        self.min_layers = min_layers

    def evaluate(self, state: RoutingState) -> StopDecision:
        max_score = max(state.current_scores.values(), default=0.0)
        if state.layer_index >= state.max_layers:
            return StopDecision(
                should_stop=True,
                reason=f"max_layers_reached ({state.layer_index}/{state.max_layers})",
                confidence=max_score,
                policy_name="score_threshold",
            )
        if state.layer_index >= self.min_layers and max_score > self.score_threshold:
            return StopDecision(
                should_stop=True,
                reason=f"score_threshold_met (max={max_score:.3f} > {self.score_threshold:.3f})",
                confidence=max_score,
                policy_name="score_threshold",
            )
        return StopDecision(
            should_stop=False,
            reason=f"below_threshold (max={max_score:.3f} <= {self.score_threshold:.3f})",
            confidence=max_score,
            policy_name="score_threshold",
        )


class BudgetAwareStopping:
    """Stops early whenever cumulative cost or wall-clock latency breaches an SLA budget."""

    def __init__(
        self,
        *,
        max_cost_usd: float = 0.02,
        max_latency_ms: float = 15000.0,
        min_layers: int = 1,
    ) -> None:
        self.max_cost_usd = max_cost_usd
        self.max_latency_ms = max_latency_ms
        self.min_layers = min_layers

    def evaluate(self, state: RoutingState) -> StopDecision:
        max_score = max(state.current_scores.values(), default=0.0)
        if state.layer_index >= state.max_layers:
            return StopDecision(
                should_stop=True,
                reason=f"max_layers_reached ({state.layer_index}/{state.max_layers})",
                confidence=max_score,
                policy_name="budget_aware",
            )
        if state.layer_index >= self.min_layers:
            if state.cumulative_cost_usd >= self.max_cost_usd:
                return StopDecision(
                    should_stop=True,
                    reason=(
                        f"cost_budget_reached (${state.cumulative_cost_usd:.5f} >= "
                        f"${self.max_cost_usd:.5f})"
                    ),
                    confidence=max_score,
                    policy_name="budget_aware",
                )
            if state.cumulative_latency_ms >= self.max_latency_ms:
                return StopDecision(
                    should_stop=True,
                    reason=(
                        f"latency_budget_reached ({state.cumulative_latency_ms:.0f}ms >= "
                        f"{self.max_latency_ms:.0f}ms)"
                    ),
                    confidence=max_score,
                    policy_name="budget_aware",
                )
        return StopDecision(
            should_stop=False,
            reason="within_budget",
            confidence=max_score,
            policy_name="budget_aware",
        )


class ConvergenceStopping:
    """Stops when the top candidate's score stabilizes across consecutive layers."""

    def __init__(self, *, delta: float = 0.015, min_layers: int = 2) -> None:
        self.delta = delta
        self.min_layers = min_layers

    def evaluate(self, state: RoutingState) -> StopDecision:
        max_score = max(state.current_scores.values(), default=0.0)
        if state.layer_index >= state.max_layers:
            return StopDecision(
                should_stop=True,
                reason=f"max_layers_reached ({state.layer_index}/{state.max_layers})",
                confidence=max_score,
                policy_name="convergence",
            )
        if state.layer_index >= self.min_layers and len(state.score_history) >= 2:
            prev_max = max(state.score_history[-2].values(), default=0.0)
            change = abs(max_score - prev_max)
            if change <= self.delta:
                return StopDecision(
                    should_stop=True,
                    reason=f"score_converged (|delta|={change:.4f} <= {self.delta:.4f})",
                    confidence=max_score,
                    policy_name="convergence",
                )
        return StopDecision(
            should_stop=False,
            reason="not_converged",
            confidence=max_score,
            policy_name="convergence",
        )


class CompositeStopping:
    """Combines multiple EarlyStoppingPolicy instances with ANY or ALL semantics."""

    def __init__(
        self,
        policies: Sequence[EarlyStoppingPolicy],
        *,
        mode: str = "any",
    ) -> None:
        if not policies:
            raise ValueError("CompositeStopping requires at least one policy.")
        if mode not in {"any", "all"}:
            raise ValueError("mode must be 'any' or 'all'")
        self.policies = list(policies)
        self.mode = mode

    def evaluate(self, state: RoutingState) -> StopDecision:
        decisions = [p.evaluate(state) for p in self.policies]
        max_score = max(state.current_scores.values(), default=0.0)
        if self.mode == "any":
            triggered = [d for d in decisions if d.should_stop]
            if triggered:
                return StopDecision(
                    should_stop=True,
                    reason="; ".join(f"{d.policy_name}:{d.reason}" for d in triggered),
                    confidence=max_score,
                    policy_name="composite(any)",
                )
            return StopDecision(
                should_stop=False,
                reason="no_policy_triggered",
                confidence=max_score,
                policy_name="composite(any)",
            )

        if all(d.should_stop for d in decisions):
            return StopDecision(
                should_stop=True,
                reason="; ".join(f"{d.policy_name}:{d.reason}" for d in decisions),
                confidence=max_score,
                policy_name="composite(all)",
            )
        return StopDecision(
            should_stop=False,
            reason="not_all_policies_triggered",
            confidence=max_score,
            policy_name="composite(all)",
        )


class AgreementAwareStopping:
    """Stops only when posterior confidence is backed by proposer answer consensus.

    Guards against overconfident/saturated ``self_score = 1.00`` outputs by blocking
    early stopping when Layer-1 proposers disagree, forcing Layer-2 cross-assessment.
    For single-model fast-path layers, stops only when the output is non-empty,
    parsed cleanly, and meets ``single_model_threshold``.
    """

    def __init__(
        self,
        *,
        score_threshold: float = 0.86,
        min_agreement: float = 0.65,
        unanimous_min_score: float = 0.78,
        single_model_threshold: float = 0.82,
        min_layers: int = 1,
    ) -> None:
        self.score_threshold = score_threshold
        self.min_agreement = min_agreement
        self.unanimous_min_score = unanimous_min_score
        self.single_model_threshold = single_model_threshold
        self.min_layers = min_layers

    def evaluate(self, state: RoutingState) -> StopDecision:
        max_score = max(state.current_scores.values(), default=0.0)
        if state.layer_index >= state.max_layers:
            return StopDecision(
                should_stop=True,
                reason=f"max_layers_reached ({state.layer_index}/{state.max_layers})",
                confidence=max_score,
                policy_name="agreement_aware",
            )
        if state.layer_index < self.min_layers or not state.layers:
            return StopDecision(
                should_stop=False,
                reason="below_min_layers",
                confidence=max_score,
                policy_name="agreement_aware",
            )

        last_outputs = state.layers[-1].outputs
        if len(last_outputs) == 1:
            sole = last_outputs[0]
            sole_score = state.current_scores.get(sole.model_id, max_score)
            clean_ok = bool(sole.answer.strip()) and not sole.parse_fallback
            if clean_ok and sole_score >= self.single_model_threshold:
                return StopDecision(
                    should_stop=True,
                    reason=f"fast_path_accepted (score={sole_score:.3f} >= {self.single_model_threshold:.3f})",
                    confidence=sole_score,
                    policy_name="agreement_aware",
                )
            return StopDecision(
                should_stop=False,
                reason=(
                    f"fast_path_escalate (clean={clean_ok}, score={sole_score:.3f} < "
                    f"{self.single_model_threshold:.3f})"
                ),
                confidence=sole_score,
                policy_name="agreement_aware",
            )

        agree = compute_answer_agreement(last_outputs, query=state.query)
        if agree.is_unanimous and max_score >= self.unanimous_min_score:
            return StopDecision(
                should_stop=True,
                reason=(
                    f"unanimous_consensus (agree=1.00, max={max_score:.3f} >= "
                    f"{self.unanimous_min_score:.3f})"
                ),
                confidence=max_score,
                policy_name="agreement_aware",
            )
        if max_score > self.score_threshold and agree.agreement_ratio >= self.min_agreement:
            return StopDecision(
                should_stop=True,
                reason=(
                    f"score_and_agreement_met (max={max_score:.3f}, "
                    f"agree={agree.agreement_ratio:.2f})"
                ),
                confidence=max_score,
                policy_name="agreement_aware",
            )
        if max_score > self.score_threshold and agree.agreement_ratio < self.min_agreement:
            return StopDecision(
                should_stop=False,
                reason=(
                    f"divergent_answers_override (max={max_score:.3f}, "
                    f"agree={agree.agreement_ratio:.2f} < {self.min_agreement:.2f})"
                ),
                confidence=max_score * agree.agreement_ratio,
                policy_name="agreement_aware",
            )
        return StopDecision(
            should_stop=False,
            reason=(
                f"below_threshold (max={max_score:.3f} <= {self.score_threshold:.3f}, "
                f"agree={agree.agreement_ratio:.2f})"
            ),
            confidence=max_score,
            policy_name="agreement_aware",
        )


def build_stopping_policy(config: StoppingConfig) -> EarlyStoppingPolicy:
    """Factory constructing a configured EarlyStoppingPolicy."""
    if config.policy == "score_threshold":
        return ScoreThresholdStopping(
            score_threshold=config.score_threshold,
            min_layers=config.min_layers,
        )
    if config.policy == "agreement_aware":
        return AgreementAwareStopping(
            score_threshold=config.score_threshold,
            min_agreement=config.min_agreement,
            unanimous_min_score=config.unanimous_min_score,
            single_model_threshold=config.single_model_threshold,
            min_layers=config.min_layers,
        )
    if config.policy == "budget_aware":
        return BudgetAwareStopping(
            max_cost_usd=config.max_cost_usd,
            max_latency_ms=config.max_latency_ms,
            min_layers=config.min_layers,
        )
    if config.policy == "convergence":
        return ConvergenceStopping(
            delta=config.convergence_delta,
            min_layers=max(2, config.min_layers),
        )
    if config.policy == "composite":
        return CompositeStopping(
            [
                AgreementAwareStopping(
                    score_threshold=config.score_threshold,
                    min_agreement=config.min_agreement,
                    unanimous_min_score=config.unanimous_min_score,
                    single_model_threshold=config.single_model_threshold,
                    min_layers=config.min_layers,
                ),
                BudgetAwareStopping(
                    max_cost_usd=config.max_cost_usd,
                    max_latency_ms=config.max_latency_ms,
                    min_layers=config.min_layers,
                ),
            ],
            mode="any",
        )
    raise ValueError(f"Unknown stopping policy: {config.policy}")
