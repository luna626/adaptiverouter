"""Core domain schemas shared across routing, scoring, judging, and benchmarking."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ModelTier(StrEnum):
    SMALL = "small"
    MID = "mid"
    STRONG = "strong"


class ModelSpec(BaseModel):
    """Static catalog metadata for a candidate model in the inference pool."""

    id: str
    api_model: str
    tier: ModelTier = ModelTier.MID
    input_cost_per_1m: float = Field(ge=0.0)
    output_cost_per_1m: float = Field(ge=0.0)
    latency_prior_ms: float = Field(gt=0.0)
    max_tokens: int = Field(default=1024, gt=0)
    is_reasoning: bool = False
    quality_prior: float = Field(default=0.5, ge=0.0, le=1.0)
    domains: list[str] = Field(default_factory=list)
    description: str = ""

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Compute reference USD cost from token counts."""
        return (
            prompt_tokens * self.input_cost_per_1m
            + completion_tokens * self.output_cost_per_1m
        ) / 1_000_000.0


class ModelPrior(BaseModel):
    """Operational quality, cost, latency (mean + p95), and reliability priors for rankers."""

    model_id: str
    quality_prior: float = Field(ge=0.0, le=1.0)
    input_cost_per_1m: float = Field(ge=0.0)
    output_cost_per_1m: float = Field(ge=0.0)
    latency_prior_ms: float = Field(gt=0.0)
    p95_latency_ms: float | None = Field(default=None, gt=0.0)
    reliability_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    observations: int = Field(default=0, ge=0)

    @property
    def effective_p95_latency_ms(self) -> float:
        return self.p95_latency_ms if self.p95_latency_ms is not None else self.latency_prior_ms


class LLMMessage(BaseModel):
    role: str
    content: str


class LLMRequest(BaseModel):
    """Provider-agnostic chat completion request."""

    model_id: str
    messages: list[LLMMessage]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = None
    response_format_json: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Provider-agnostic chat completion response with cost and timing telemetry."""

    model_id: str
    api_model: str
    text: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    queue_wait_ms: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    finish_reason: str = "stop"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProposerOutput(BaseModel):
    """Parsed output of a single proposer invocation inside an intermediate layer."""

    model_id: str
    answer: str
    self_score: float | None = Field(default=None, ge=0.0, le=1.0)
    peer_scores: list[float] = Field(default_factory=list)
    raw_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    parse_fallback: bool = False


class StopDecision(BaseModel):
    """Outcome of evaluating an early-stopping policy at a routing layer boundary."""

    should_stop: bool
    reason: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    policy_name: str = ""


class LayerTrace(BaseModel):
    """Full execution trace of one collaborative proposer layer."""

    layer_index: int
    scores_before: dict[str, float]
    selected_models: list[str]
    outputs: list[ProposerOutput]
    scores_after: dict[str, float]
    stop_decision: StopDecision | None = None
    layer_cost_usd: float = 0.0
    layer_latency_ms: float = 0.0
    layer_wall_clock_ms: float = 0.0
    agreement_ratio: float | None = None
    is_unanimous: bool = False
    cancelled_stragglers: list[str] = Field(default_factory=list)


class RoutingState(BaseModel):
    """Immutable-style snapshot passed to early-stopping policies after each layer."""

    query: str
    layer_index: int
    max_layers: int
    current_scores: dict[str, float]
    score_history: list[dict[str, float]] = Field(default_factory=list)
    layers: list[LayerTrace] = Field(default_factory=list)
    cumulative_cost_usd: float = 0.0
    cumulative_latency_ms: float = 0.0


class RoutingResult(BaseModel):
    """Final output and observability payload returned by any router or baseline."""

    strategy_name: str
    query: str
    final_answer: str
    aggregator_model_id: str
    layers: list[LayerTrace] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    inference_latency_ms: float = 0.0
    wall_clock_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_llm_calls: int = 0
    judge_json_calls: int = 0
    judge_parse_fallbacks: int = 0
    cancelled_stragglers: int = 0
    aggregator_bypassed: bool = False
    fast_path_used: bool = False
    early_stopped: bool = False
    stop_reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
