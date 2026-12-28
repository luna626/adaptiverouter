"""Zero-cost deterministic mock LLM client for offline testing and Pareto benchmarks.

Simulates realistic domain specialization, token usage, latency, self/cross-assessment
calibration, and multi-layer answer synthesis without spending API quota.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from adaptiverouter.registry import ModelRegistry
from adaptiverouter.types import LLMRequest, LLMResponse

# Domain specialization matrix (matches model tiers & strengths in configs/models.yaml).
# Higher values indicate stronger native capability in that domain.
DEFAULT_DOMAIN_CAPABILITIES: dict[str, dict[str, float]] = {
    "inkling-2-mini": {
        "math": 0.34,
        "coding": 0.40,
        "logic": 0.44,
        "reading_qa": 0.78,
        "science_bio": 0.48,
        "simple_general": 0.94,
        "general": 0.70,
    },
    "nemotron-3-nano-30b": {
        "math": 0.52,
        "coding": 0.58,
        "logic": 0.62,
        "reading_qa": 0.84,
        "science_bio": 0.68,
        "simple_general": 0.95,
        "general": 0.76,
    },
    "nemotron-3.5-lightning-30b": {
        "math": 0.56,
        "coding": 0.60,
        "logic": 0.70,
        "reading_qa": 0.89,
        "science_bio": 0.92,
        "simple_general": 0.94,
        "general": 0.82,
    },
    "qwen4-35b-a3b": {
        "math": 0.94,
        "coding": 0.86,
        "logic": 0.92,
        "reading_qa": 0.75,
        "science_bio": 0.64,
        "simple_general": 0.94,
        "general": 0.79,
    },
    "laguna-xs-2.1": {
        "math": 0.72,
        "coding": 0.95,
        "logic": 0.84,
        "reading_qa": 0.70,
        "science_bio": 0.56,
        "simple_general": 0.88,
        "general": 0.74,
    },
    "nemotron-3.5-super-120b": {
        "math": 0.82,
        "coding": 0.85,
        "logic": 0.88,
        "reading_qa": 0.92,
        "science_bio": 0.90,
        "simple_general": 0.96,
        "general": 0.90,
    },
}

# Average completion token budget per tier (reasoning models generate longer traces).
DEFAULT_COMPLETION_TOKENS: dict[str, int] = {
    "inkling-2-mini": 150,
    "nemotron-3-nano-30b": 210,
    "nemotron-3.5-lightning-30b": 260,
    "qwen4-35b-a3b": 340,
    "laguna-xs-2.1": 280,
    "nemotron-3.5-super-120b": 420,
}

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "math": (
        "solve",
        "equation",
        "integral",
        "derivative",
        "probability",
        "sum",
        "remainder",
        "modulo",
        "polynomial",
        "triangle",
        "prime",
        "factorial",
        "matrix",
        "calculate",
        "%",
    ),
    "coding": (
        "python",
        "function",
        "algorithm",
        "complexity",
        "bug",
        "sql",
        "code",
        "regex",
        "array",
        "binary search",
        "recursion",
        "linked list",
        "def ",
        "big-o",
        "git",
    ),
    "logic": (
        "syllogism",
        "implies",
        "truth",
        "knights",
        "sequence",
        "deduce",
        "if and only if",
        "contradiction",
        "puzzle",
        "necessarily",
        "logical",
        "paradox",
        "statements",
    ),
    "science_bio": (
        "mitochondria",
        "enzyme",
        "dna",
        "rna",
        "protein",
        "cell",
        "antibody",
        "clinical",
        "gene",
        "photosynthesis",
        "neuron",
        "allele",
        "metabolism",
        "pharmacology",
        "biology",
        "vaccine",
        "isotope",
    ),
    "reading_qa": (
        "passage",
        "according to",
        "author",
        "excerpt",
        "context",
        "summarize",
        "stated in",
        "paragraph",
    ),
}


@dataclass
class MockTaskSpec:
    """Reference task entry used by MockLLMClient during deterministic benchmarks."""

    query: str
    domain: str
    answer: str
    difficulty: float = 0.2
    distractors: list[str] = field(default_factory=list)


def infer_domain(query: str) -> str:
    """Lightweight keyword heuristic for ad-hoc mock routing queries."""
    lower = query.lower()
    scores: dict[str, int] = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        scores[domain] = sum(1 for kw in keywords if kw in lower)
    best_domain, best_hits = max(scores.items(), key=lambda kv: kv[1])
    return best_domain if best_hits > 0 else "general"


def _deterministic_unit(seed: int, *parts: str) -> float:
    """Hash inputs into a reproducible float in [0, 1)."""
    payload = f"{seed}|" + "|".join(parts)
    h = hashlib.sha256(payload.encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big")
    return val / float(1 << 64)


def _extract_peer_answers(prompt_text: str) -> list[str]:
    """Parse candidate responses embedded in aggregation / cross-assessment prompts."""
    # Matches `ANSWER_0: ...` or `1. ...` blocks produced by our prompt builders.
    matches = re.findall(r"ANSWER_\d+:\s*(.+?)(?=\nANSWER_\d+:|\n\*\*Your objectives|\Z)", prompt_text, flags=re.S)
    if matches:
        return [m.strip() for m in matches]
    numbered = re.findall(r"(?m)^\d+\.\s+(.+)$", prompt_text)
    return [m.strip() for m in numbered]


def _extract_user_query(messages: list[Any]) -> str:
    """Recover the underlying user query from either raw or aggregation prompts."""
    user_text = "\n".join(m.content for m in messages if m.role == "user")
    marker = "User query:"
    if marker in user_text:
        after = user_text.split(marker, 1)[1].strip()
        # Stop before any trailing instructions if present.
        for stop_tok in ("\n\nResponses from", "\n\nHere are several", "\n\n**Your objectives"):
            if stop_tok in after:
                after = after.split(stop_tok, 1)[0].strip()
        return after
    return user_text.strip()


class MockLLMClient:
    """Deterministic simulator implementing the LLMClient protocol at zero API cost.

    Supports optional stress-test bottleneck injection:
    - ``overconfident_self_score_rate``: fraction of self-assessments saturated to 1.00.
    - ``straggler_models``: mapping ``model_id -> (spike_prob, spike_latency_ms)``.
    - ``latency_sleep_scale``: optional real asyncio.sleep scaling for quorum-cutoff tests.
    - ``update_priors_telemetry``: feed simulated latency/success back into registry.priors.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        seed: int = 42,
        capabilities: dict[str, dict[str, float]] | None = None,
        task_oracle: dict[str, MockTaskSpec] | None = None,
        overconfident_self_score_rate: float = 0.0,
        straggler_models: dict[str, tuple[float, float]] | None = None,
        latency_sleep_scale: float = 0.0,
        update_priors_telemetry: bool = False,
    ) -> None:
        self._registry = registry
        self._seed = seed
        self._capabilities = capabilities or DEFAULT_DOMAIN_CAPABILITIES
        self._overconfident_rate = max(0.0, min(1.0, overconfident_self_score_rate))
        self._straggler_models = dict(straggler_models or {})
        self._latency_sleep_scale = max(0.0, float(latency_sleep_scale))
        self._update_telemetry = update_priors_telemetry
        self._oracle: dict[str, MockTaskSpec] = {}
        if task_oracle:
            for k, v in task_oracle.items():
                self._oracle[self._normalize_key(k)] = v

    @staticmethod
    def _normalize_key(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    def register_tasks(self, tasks: list[MockTaskSpec]) -> None:
        for task in tasks:
            self._oracle[self._normalize_key(task.query)] = task

    def _model_capability(self, model_id: str, domain: str) -> float:
        spec = self._registry.get(model_id)
        domain_map = self._capabilities.get(model_id)
        if domain_map and domain in domain_map:
            return domain_map[domain]
        return spec.quality_prior

    async def complete(self, request: LLMRequest) -> LLMResponse:
        spec = self._registry.get(request.model_id)
        full_prompt = "\n".join(m.content for m in request.messages)
        user_query = _extract_user_query(request.messages)
        task = self._oracle.get(self._normalize_key(user_query))

        domain = task.domain if task else infer_domain(user_query)
        difficulty = task.difficulty if task else 0.20
        base_cap = self._model_capability(spec.id, domain)

        role_tag = str(request.metadata.get("role", "direct"))
        layer_idx = int(request.metadata.get("layer", 1))
        peer_answers = _extract_peer_answers(full_prompt)

        # Compute probability of producing the correct answer.
        # Difficulty shifts probability downward; strong peer answers boost synthesis,
        # while noisy/mostly-wrong peer sets (e.g., dense MoA with weak models) dilute accuracy.
        p_correct = base_cap - 0.35 * (difficulty - 0.25)
        correct_peers = 0
        if task and peer_answers:
            for ans in peer_answers:
                if task.answer.lower() in ans.lower():
                    correct_peers += 1
            peer_ratio = correct_peers / len(peer_answers)
            if peer_ratio >= 0.5:
                # Collaborative boost when good proposers are present.
                p_correct += 0.22 * peer_ratio * (0.5 + 0.5 * base_cap)
            elif correct_peers > 0:
                # Minority correct signal can still be recovered by strong models,
                # whereas weak/noisy dense sets suffer slight dilution.
                if base_cap >= 0.80:
                    p_correct += 0.06
                else:
                    p_correct -= 0.08 * (1.0 - peer_ratio)
            else:
                # All peers wrong pulls weaker synthesizers downward.
                p_correct -= 0.14 * (1.0 - base_cap)

        p_correct = max(0.05, min(0.98, p_correct))
        draw = _deterministic_unit(self._seed, spec.id, user_query, role_tag, str(layer_idx))
        is_correct = draw < p_correct

        if task:
            if is_correct:
                answer_text = f"Final Answer: {task.answer}"
            else:
                distractors = task.distractors or ["Unable to determine", "None of the above"]
                d_idx = int(
                    _deterministic_unit(self._seed + 7, spec.id, user_query, str(layer_idx))
                    * len(distractors)
                ) % len(distractors)
                answer_text = f"Final Answer: {distractors[d_idx]}"
        else:
            answer_text = (
                f"[{spec.id} | domain={domain}] Synthesized response for: {user_query[:96]}"
            )

        wants_peer_scores = "peer_scores" in full_prompt
        wants_self_score = "self_score" in full_prompt
        wants_sparse_filter = role_tag == "sparse_judge"

        if wants_sparse_filter:
            # Sparse MoA judge scores each response and returns selected indices.
            scored_indices = self._score_peers(spec.id, base_cap, peer_answers, task, user_query)
            keep = [
                idx
                for idx, _ in sorted(
                    enumerate(scored_indices), key=lambda kv: kv[1], reverse=True
                )[: max(1, min(3, len(peer_answers)))]
            ]
            text = json.dumps({"selected_indices": keep, "scores": scored_indices})
        elif wants_self_score or wants_peer_scores:
            payload: dict[str, Any] = {"answer": answer_text}
            if wants_self_score:
                # Optional overconfidence injection reproducing live NIM self_score=1.00 saturation.
                overconf_draw = _deterministic_unit(
                    self._seed + 41, spec.id, user_query, "overconf", str(layer_idx)
                )
                if self._overconfident_rate > 0.0 and overconf_draw < self._overconfident_rate:
                    payload["self_score"] = 1.0
                else:
                    # Self-assessment confidence: correlated with actual correctness & capability.
                    noise = (
                        _deterministic_unit(self._seed + 13, spec.id, user_query, "self", str(layer_idx))
                        - 0.5
                    ) * (0.28 - 0.14 * base_cap)
                    base_conf = (0.76 + 0.18 * base_cap) if is_correct else (0.34 + 0.22 * (1.0 - base_cap))
                    payload["self_score"] = round(max(0.05, min(0.99, base_conf + noise)), 4)
            if wants_peer_scores and peer_answers:
                payload["peer_scores"] = self._score_peers(
                    spec.id, base_cap, peer_answers, task, user_query
                )
            text = json.dumps(payload)
        else:
            text = answer_text

        # Realistic token & latency accounting based on actual prompt length and model tier.
        prompt_tokens = max(24, int(len(full_prompt) / 3.8))
        base_out = DEFAULT_COMPLETION_TOKENS.get(spec.id, 220)
        if wants_sparse_filter:
            completion_tokens = 60 + 12 * len(peer_answers)
        elif role_tag == "aggregator":
            completion_tokens = int(base_out * 1.15)
        else:
            jitter = 0.85 + 0.30 * _deterministic_unit(self._seed + 19, spec.id, user_query, str(layer_idx))
            completion_tokens = max(40, int(base_out * jitter))

        # Latency scales gently with prompt length (prefill) and completion tokens (decode).
        prefill_overhead_ms = prompt_tokens * 0.18
        decode_scale = completion_tokens / max(base_out, 1)
        lat_jitter = 0.90 + 0.20 * _deterministic_unit(self._seed + 23, spec.id, user_query, str(layer_idx))
        latency_ms = (spec.latency_prior_ms * decode_scale + prefill_overhead_ms) * lat_jitter

        # Optional tail-latency straggler spike injection (e.g., 14–22s NIM tail spikes).
        if spec.id in self._straggler_models:
            spike_prob, spike_ms = self._straggler_models[spec.id]
            spike_draw = _deterministic_unit(self._seed + 53, spec.id, user_query, role_tag, str(layer_idx))
            if spike_draw < spike_prob:
                latency_ms = spike_ms * (0.85 + 0.30 * _deterministic_unit(self._seed + 59, spec.id, user_query))

        if self._latency_sleep_scale > 0.0:
            await asyncio.sleep((latency_ms * self._latency_sleep_scale) / 1000.0)

        cost_usd = spec.estimate_cost_usd(prompt_tokens, completion_tokens)
        if self._update_telemetry:
            self._registry.priors.observe(spec.id, latency_ms=latency_ms, success=True)

        return LLMResponse(
            model_id=spec.id,
            api_model=spec.api_model,
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
            cost_usd=cost_usd,
            finish_reason="stop",
            metadata={"mock_domain": domain, "mock_correct": is_correct},
        )

    def _score_peers(
        self,
        judge_id: str,
        judge_cap: float,
        peer_answers: list[str],
        task: MockTaskSpec | None,
        user_query: str,
    ) -> list[float]:
        scores: list[float] = []
        for idx, ans in enumerate(peer_answers):
            noise = (
                _deterministic_unit(self._seed + 31, judge_id, user_query, f"peer_{idx}") - 0.5
            ) * (0.24 - 0.12 * judge_cap)
            if task:
                peer_is_correct = task.answer.lower() in ans.lower()
                raw = (0.80 + 0.14 * judge_cap) if peer_is_correct else (0.24 + 0.16 * (1.0 - judge_cap))
            else:
                raw = 0.65
            scores.append(round(max(0.05, min(0.99, raw + noise)), 4))
        return scores

    async def aclose(self) -> None:
        return None
