"""Adaptive Multi-LLM Inference Router orchestrator.

Executes pre-inference-free query scoring, complexity-aware dynamic Layer-1 fast-path,
quorum-bounded parallel proposer dispatch with straggler cancellation, Mixture-of-Judges
posterior score refinement, multi-objective model ranking, decoupled agreement-aware early
stopping, and optional unanimous-consensus aggregator bypass.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Sequence

from adaptiverouter.clients.base import LLMClient
from adaptiverouter.config import RouterEngineConfig
from adaptiverouter.judges.agreement import compute_answer_agreement
from adaptiverouter.judges.mixture import MixtureOfJudges, ScoreRefiner
from adaptiverouter.judges.parser import parse_proposer_response
from adaptiverouter.judges.prompts import (
    build_aggregator_messages,
    build_intermediate_messages,
    build_layer1_messages,
)
from adaptiverouter.ranking.base import ModelRanker
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.scoring.base import QueryScorer
from adaptiverouter.scoring.complexity import estimate_query_complexity
from adaptiverouter.stopping.base import EarlyStoppingPolicy
from adaptiverouter.types import (
    LayerTrace,
    LLMRequest,
    ModelTier,
    ProposerOutput,
    RoutingResult,
    RoutingState,
)


class AdaptiveMoARouter:
    """Layer-wise adaptive Mixture-of-Agents router with cleanly decoupled policies."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        client: LLMClient,
        scorer: QueryScorer,
        refiner: ScoreRefiner,
        ranker: ModelRanker,
        stopping_policy: EarlyStoppingPolicy,
        config: RouterEngineConfig | None = None,
        name: str = "adaptive_router",
        fixed_aggregator_id: str | None = None,
        time_scale: float = 1.0,
    ) -> None:
        self.name = name
        self.registry = registry
        self.client = client
        self.scorer = scorer
        self.refiner = refiner
        self.ranker = ranker
        self.stopping_policy = stopping_policy
        self.config = config or RouterEngineConfig()
        self.fixed_aggregator_id = fixed_aggregator_id
        # 1.0 for real-time execution; <1.0 enables fast real-asyncio quorum tests with scaled mock sleeps.
        self.time_scale = max(1e-4, float(time_scale))

    async def run(self, query: str) -> RoutingResult:
        """Alias implementing the shared InferenceStrategy interface."""
        return await self.route(query)

    def _maybe_select_fast_path_model(
        self,
        query: str,
        prior_scores: dict[str, float],
        complexity: float,
    ) -> str | None:
        """Return a single small-tier model for low-complexity queries when criteria pass."""
        if not self.config.enable_easy_fast_path:
            return None
        if complexity > self.config.fast_path_max_complexity:
            return None
        small_models = [m.id for m in self.registry.list_models(tier=ModelTier.SMALL)]
        if not small_models:
            return None
        best_overall = max(prior_scores.values(), default=0.0)
        eligible_small = [
            m
            for m in small_models
            if prior_scores[m] >= self.config.fast_path_min_score
            and (best_overall - prior_scores[m]) <= self.config.fast_path_max_gap_to_best
        ]
        if not eligible_small:
            return None
        priors = self.registry.get_all_priors(self.registry.model_ids)
        ranked_small = self.ranker.select(
            {m: prior_scores[m] for m in eligible_small},
            {m: priors[m] for m in eligible_small},
            top_k=1,
        )
        return ranked_small[0]

    async def route(self, query: str) -> RoutingResult:
        """Execute full adaptive multi-layer routing for a single user query."""
        t_wall_start = time.perf_counter()
        model_ids = self.registry.model_ids
        complexity = estimate_query_complexity(query)

        # Step 1 (Layer 1 prior): pre-inference-free coarse scoring (s_1).
        prior_scores = self.scorer.score(query, model_ids)
        current_scores = dict(prior_scores)
        score_history: list[dict[str, float]] = [dict(prior_scores)]

        layers: list[LayerTrace] = []
        last_outputs: list[ProposerOutput] = []

        total_cost = 0.0
        total_inference_latency = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_calls = 0
        judge_json_calls = 0
        judge_parse_fallbacks = 0
        cancelled_stragglers_total = 0
        fast_path_used = False
        early_stopped = False
        stop_reason = ""

        enable_self = (
            self.refiner.config.enable_self_assessment
            if isinstance(self.refiner, MixtureOfJudges)
            else True
        )

        for layer_idx in range(1, self.config.max_layers + 1):
            t_layer_wall = time.perf_counter()
            priors = self.registry.get_all_priors(model_ids)

            if layer_idx == 1:
                fast_model = self._maybe_select_fast_path_model(query, prior_scores, complexity)
                if fast_model is not None:
                    selected_models = [fast_model]
                    fast_path_used = True
                else:
                    top_k = min(self.config.top_k_for_layer(layer_idx), len(model_ids))
                    selected_models = self.ranker.select(current_scores, priors, top_k=top_k)
            else:
                top_k = min(self.config.top_k_for_layer(layer_idx), len(model_ids))
                selected_models = self.ranker.select(current_scores, priors, top_k=top_k)

            cross_judge_ids: set[str] = set()
            if layer_idx >= 2 and isinstance(self.refiner, MixtureOfJudges):
                cross_judge_ids = self.refiner.select_cross_judge_ids(
                    selected_models, current_scores
                )

            outputs, layer_json_calls, cancelled_models = await self._run_proposer_layer(
                query=query,
                layer_idx=layer_idx,
                selected_models=selected_models,
                prior_outputs=last_outputs if layer_idx >= 2 else None,
                enable_self_assessment=enable_self,
                cross_judge_ids=cross_judge_ids,
                complexity=complexity,
            )
            layer_wall_ms = (time.perf_counter() - t_layer_wall) * 1000.0

            layer_cost = sum(o.cost_usd for o in outputs)
            layer_latency = max((o.latency_ms for o in outputs), default=0.0)
            total_cost += layer_cost
            total_inference_latency += layer_latency
            total_prompt_tokens += sum(o.prompt_tokens for o in outputs)
            total_completion_tokens += sum(o.completion_tokens for o in outputs)
            total_calls += len(outputs)
            judge_json_calls += layer_json_calls
            judge_parse_fallbacks += sum(1 for o in outputs if o.parse_fallback)
            cancelled_stragglers_total += len(cancelled_models)

            agree = compute_answer_agreement(outputs, query=query)

            # Posterior score correction via Mixture of Judges.
            refined_scores = self.refiner.refine(
                prior_scores=prior_scores,
                current_scores=current_scores,
                layer_outputs=outputs,
                prev_layer_outputs=last_outputs if layer_idx >= 2 else None,
                layer_index=layer_idx,
            )
            score_history.append(dict(refined_scores))

            # Update live PriorsProvider with calibrated posterior signals (never raw 1.0 self).
            if self.config.update_posterior_quality_priors:
                self._observe_posterior_quality(outputs, last_outputs if layer_idx >= 2 else None, agree)

            layer_trace = LayerTrace(
                layer_index=layer_idx,
                scores_before=dict(current_scores),
                selected_models=selected_models,
                outputs=outputs,
                scores_after=dict(refined_scores),
                stop_decision=None,
                layer_cost_usd=layer_cost,
                layer_latency_ms=layer_latency,
                layer_wall_clock_ms=layer_wall_ms,
                agreement_ratio=agree.agreement_ratio if agree.num_valid > 0 else None,
                is_unanimous=agree.is_unanimous,
                cancelled_stragglers=cancelled_models,
            )
            state = RoutingState(
                query=query,
                layer_index=layer_idx,
                max_layers=self.config.max_layers,
                current_scores=refined_scores,
                score_history=score_history,
                layers=[*layers, layer_trace],
                cumulative_cost_usd=total_cost,
                cumulative_latency_ms=total_inference_latency,
            )
            decision = self.stopping_policy.evaluate(state)
            layers.append(layer_trace.model_copy(update={"stop_decision": decision}))

            current_scores = refined_scores
            last_outputs = outputs

            if decision.should_stop:
                early_stopped = layer_idx < self.config.max_layers
                stop_reason = decision.reason
                break

        # Final aggregation stage (Eq. 19) with optional unanimous/fast-path bypass.
        priors = self.registry.get_all_priors(model_ids)
        if self.fixed_aggregator_id is not None:
            agg_model_id = self.fixed_aggregator_id
        else:
            agg_model_id = self.ranker.select(current_scores, priors, top_k=1)[0]

        last_layer = layers[-1] if layers else None
        unanimous_bypass = bool(
            self.config.bypass_aggregator_on_unanimous_consensus
            and last_layer is not None
            and last_layer.is_unanimous
            and len(last_outputs) >= 2
        )
        sole_output = last_outputs[0] if len(last_outputs) == 1 else None
        stop_reason_str = (
            last_layer.stop_decision.reason
            if last_layer is not None and last_layer.stop_decision is not None
            else ""
        )
        budget_only_stop = (
            "budget_aware:" in stop_reason_str and "agreement_aware:" not in stop_reason_str
        )
        single_winner_bypass = bool(
            (fast_path_used or self.config.bypass_aggregator_on_layer1_single_winner)
            and len(layers) == 1
            and sole_output is not None
            and bool(sole_output.answer.strip())
            and not sole_output.parse_fallback
            and not budget_only_stop
        )
        can_bypass = (
            not self.config.run_final_aggregator
            or single_winner_bypass
            or unanimous_bypass
        )

        aggregator_latency_ms = 0.0
        aggregator_bypassed = False
        aggregator_fallback = False
        if can_bypass and last_outputs:
            aggregator_bypassed = True
            if unanimous_bypass:
                agree = compute_answer_agreement(last_outputs, query=query)
                pool = [
                    o for o in last_outputs if o.model_id in set(agree.plurality_model_ids)
                ] or last_outputs
                best_output = max(pool, key=lambda o: current_scores.get(o.model_id, 0.0))
            else:
                best_output = max(
                    last_outputs,
                    key=lambda o: current_scores.get(o.model_id, 0.0),
                )
            final_answer = best_output.answer
            agg_model_id = best_output.model_id
        else:
            agg_messages = build_aggregator_messages(query, last_outputs)
            # Build ordered failover list (primary aggregator, then next-ranked candidate).
            if self.fixed_aggregator_id is not None:
                agg_candidates = [self.fixed_aggregator_id]
            else:
                agg_candidates = self.ranker.select(
                    current_scores, priors, top_k=min(2, len(model_ids))
                )
            agg_resp = None
            for cand_id in agg_candidates:
                try:
                    agg_resp = await self.client.complete(
                        LLMRequest(
                            model_id=cand_id,
                            messages=agg_messages,
                            temperature=self.config.aggregator_temperature,
                            metadata={"role": "aggregator", "layer": len(layers) + 1},
                        )
                    )
                    agg_model_id = cand_id
                    break
                except Exception:
                    aggregator_fallback = True
                    self.registry.priors.observe(cand_id, success=False)
            if agg_resp is not None:
                final_answer = agg_resp.text.strip()
                aggregator_latency_ms = agg_resp.latency_ms
                total_cost += agg_resp.cost_usd
                total_inference_latency += agg_resp.latency_ms
                total_prompt_tokens += agg_resp.prompt_tokens
                total_completion_tokens += agg_resp.completion_tokens
                total_calls += 1
            elif last_outputs:
                # Graceful degradation: return best completed proposer output rather than crashing.
                best_output = max(
                    last_outputs,
                    key=lambda o: current_scores.get(o.model_id, 0.0),
                )
                final_answer = best_output.answer
                agg_model_id = best_output.model_id
                aggregator_bypassed = True
            else:
                final_answer = ""

        wall_clock_ms = (time.perf_counter() - t_wall_start) * 1000.0

        return RoutingResult(
            strategy_name=self.name,
            query=query,
            final_answer=final_answer,
            aggregator_model_id=agg_model_id,
            layers=layers,
            total_cost_usd=total_cost,
            total_latency_ms=total_inference_latency,
            inference_latency_ms=total_inference_latency,
            wall_clock_ms=wall_clock_ms,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_llm_calls=total_calls,
            judge_json_calls=judge_json_calls,
            judge_parse_fallbacks=judge_parse_fallbacks,
            cancelled_stragglers=cancelled_stragglers_total,
            aggregator_bypassed=aggregator_bypassed,
            fast_path_used=fast_path_used,
            early_stopped=early_stopped,
            stop_reason=stop_reason,
            metadata={
                "layers_executed": len(layers),
                "aggregator_latency_ms": aggregator_latency_ms,
                "aggregator_fallback": aggregator_fallback,
                "query_complexity": complexity,
                "prior_scores": prior_scores,
                "final_scores": current_scores,
            },
        )

    def _observe_posterior_quality(
        self,
        outputs: Sequence[ProposerOutput],
        prev_outputs: Sequence[ProposerOutput] | None,
        agree,
    ) -> None:
        """Feed calibrated peer/consensus quality evidence back into PriorsProvider."""
        # 1. Cross-assessment peer scores from Layer >= 2.
        if prev_outputs:
            for out in outputs:
                if len(out.peer_scores) >= len(prev_outputs):
                    for prev_o, p_score in zip(prev_outputs, out.peer_scores, strict=False):
                        self.registry.priors.observe(prev_o.model_id, quality_score=p_score)
                    break

        # 2. Multi-agent consensus agreement signal (when >=2 models concur).
        if len(outputs) >= 2 and agree.plurality_count >= 2:
            winners = set(agree.plurality_model_ids)
            for out in outputs:
                q_signal = 0.85 if out.model_id in winners else 0.35
                self.registry.priors.observe(out.model_id, quality_score=q_signal)

    async def _run_proposer_layer(
        self,
        *,
        query: str,
        layer_idx: int,
        selected_models: Sequence[str],
        prior_outputs: Sequence[ProposerOutput] | None,
        enable_self_assessment: bool,
        cross_judge_ids: set[str],
        complexity: float,
    ) -> tuple[list[ProposerOutput], int, list[str]]:
        json_expected_count = 0

        async def _invoke(model_id: str) -> ProposerOutput:
            nonlocal json_expected_count
            is_cross_judge = model_id in cross_judge_ids and bool(prior_outputs)
            expect_json = enable_self_assessment or is_cross_judge
            if expect_json:
                json_expected_count += 1
            if layer_idx == 1 or not prior_outputs:
                messages = build_layer1_messages(
                    query,
                    enable_self_assessment=enable_self_assessment,
                )
                expected_peers = 0
            else:
                messages = build_intermediate_messages(
                    query,
                    prior_outputs,
                    enable_self_assessment=enable_self_assessment,
                    enable_cross_assessment=is_cross_judge,
                )
                expected_peers = len(prior_outputs) if is_cross_judge else 0

            resp = await self.client.complete(
                LLMRequest(
                    model_id=model_id,
                    messages=messages,
                    temperature=self.config.temperature,
                    response_format_json=expect_json,
                    metadata={
                        "role": "proposer",
                        "layer": layer_idx,
                        "is_cross_judge": is_cross_judge,
                    },
                )
            )
            parsed = parse_proposer_response(
                resp.text,
                expect_json=expect_json,
                expect_self_score=enable_self_assessment,
                expected_peer_count=expected_peers,
            )
            return ProposerOutput(
                model_id=model_id,
                answer=parsed.answer,
                self_score=parsed.self_score if enable_self_assessment else None,
                peer_scores=parsed.peer_scores if is_cross_judge else [],
                raw_text=resp.text,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                cost_usd=resp.cost_usd,
                latency_ms=resp.latency_ms,
                parse_fallback=parsed.parse_fallback,
            )

        quorum_k = self.config.quorum_k
        use_quorum = (
            quorum_k is not None
            and 0 < quorum_k < len(selected_models)
        )
        if not use_quorum:
            raw_results = await asyncio.gather(
                *(_invoke(mid) for mid in selected_models),
                return_exceptions=True,
            )
            outputs: list[ProposerOutput] = []
            last_exc: BaseException | None = None
            for mid, res in zip(selected_models, raw_results, strict=True):
                if isinstance(res, BaseException):
                    last_exc = res
                    self.registry.priors.observe(mid, success=False)
                else:
                    outputs.append(res)
            if not outputs and last_exc is not None:
                raise last_exc
            completed_json = sum(
                1
                for o in outputs
                if enable_self_assessment or (o.model_id in cross_judge_ids and bool(prior_outputs))
            )
            return outputs, completed_json, []

        assert quorum_k is not None
        t_start = time.perf_counter()
        task_to_model: dict[asyncio.Task[ProposerOutput], str] = {
            asyncio.create_task(_invoke(mid)): mid for mid in selected_models
        }
        pending: set[asyncio.Task[ProposerOutput]] = set(task_to_model.keys())
        completed_by_model: dict[str, ProposerOutput] = {}

        # Wait until quorum_k tasks finish (with bounded fallback wait once >=1 proposer succeeds).
        first_complete_ts: float | None = None
        quorum_timed_out = False
        while pending and len(completed_by_model) < quorum_k:
            wait_timeout: float | None = None
            if first_complete_ts is not None and self.config.quorum_wait_ms is not None:
                cap_s = (self.config.quorum_wait_ms * self.time_scale) / 1000.0
                wait_timeout = max(0.0, cap_s - (time.perf_counter() - first_complete_ts))
            done, pending = await asyncio.wait(
                pending,
                timeout=wait_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                quorum_timed_out = True
                break
            for task in done:
                mid = task_to_model[task]
                try:
                    completed_by_model[mid] = task.result()
                    if first_complete_ts is None:
                        first_complete_ts = time.perf_counter()
                except Exception:
                    # Failed call reduces reliability; continue collecting remaining proposers.
                    self.registry.priors.observe(mid, success=False)

        # Once quorum_k finish (or fallback wait expires), apply bounded grace window then cancel stragglers.
        cancelled_models: list[str] = []
        if pending and completed_by_model:
            if not quorum_timed_out:
                quorum_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                agree_so_far = compute_answer_agreement(
                    list(completed_by_model.values()), query=query
                )
                if agree_so_far.is_unanimous:
                    grace_ms = self.config.consensus_grace_ms * self.time_scale
                else:
                    scaled_cap = (
                        self.config.straggler_grace_ms * (1.0 + 0.5 * complexity) * self.time_scale
                    )
                    grace_ms = min(
                        scaled_cap, self.config.straggler_grace_multiplier * quorum_elapsed_ms
                    )

                done, pending = await asyncio.wait(
                    pending,
                    timeout=max(0.0, grace_ms / 1000.0),
                )
                for task in done:
                    mid = task_to_model[task]
                    with contextlib.suppress(Exception):
                        completed_by_model[mid] = task.result()

            # Cancel remaining tail stragglers cleanly and record telemetry.
            # Only penalize reliability on genuine quorum stalls (quorum_timed_out);
            # post-consensus cancellations record a right-censored latency estimate
            # without falsely marking healthy slower peers as failed/unreliable.
            if pending:
                elapsed_unscaled_ms = ((time.perf_counter() - t_start) * 1000.0) / self.time_scale
                censored_lat_ms = max(
                    elapsed_unscaled_ms * 2.0,
                    self.config.straggler_grace_ms * 3.0,
                )
                for task in pending:
                    mid = task_to_model[task]
                    cancelled_models.append(mid)
                    task.cancel()
                    self.registry.priors.observe(
                        mid,
                        latency_ms=censored_lat_ms,
                        success=False if quorum_timed_out else None,
                    )
                for task in pending:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

        # Preserve original selected_models ordering for completed outputs.
        ordered_outputs = [
            completed_by_model[mid] for mid in selected_models if mid in completed_by_model
        ]
        # Adjust json_expected_count to count only completed outputs that expected JSON.
        completed_json = sum(
            1
            for mid in selected_models
            if mid in completed_by_model
            and (enable_self_assessment or (mid in cross_judge_ids and bool(prior_outputs)))
        )
        return ordered_outputs, completed_json, cancelled_models
