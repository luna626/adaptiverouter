"""Apples-to-apples baseline inference strategies sharing the same client & accounting."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Protocol, runtime_checkable

from adaptiverouter.clients.base import LLMClient
from adaptiverouter.judges.prompts import (
    build_aggregator_messages,
    build_intermediate_messages,
    build_layer1_messages,
    build_sparse_judge_messages,
)
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.types import (
    LayerTrace,
    LLMRequest,
    ModelTier,
    ProposerOutput,
    RoutingResult,
)


@runtime_checkable
class InferenceStrategy(Protocol):
    """Common interface implemented by AdaptiveMoARouter and every benchmark baseline."""

    name: str

    async def run(self, query: str) -> RoutingResult:
        """Execute inference for a single query and return a RoutingResult."""
        ...


class SingleModelRunner:
    """Direct single-model baseline (used for Single Cheap and Single Strong)."""

    def __init__(
        self,
        *,
        name: str,
        model_id: str,
        client: LLMClient,
        registry: ModelRegistry,
        temperature: float = 0.2,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.client = client
        self.registry = registry
        self.temperature = temperature
        self.registry.get(model_id)

    async def run(self, query: str) -> RoutingResult:
        t_wall_start = time.perf_counter()
        messages = build_layer1_messages(query, enable_self_assessment=False)
        resp = await self.client.complete(
            LLMRequest(
                model_id=self.model_id,
                messages=messages,
                temperature=self.temperature,
                metadata={"role": "single", "layer": 1},
            )
        )
        wall_clock_ms = (time.perf_counter() - t_wall_start) * 1000.0
        return RoutingResult(
            strategy_name=self.name,
            query=query,
            final_answer=resp.text.strip(),
            aggregator_model_id=self.model_id,
            layers=[],
            total_cost_usd=resp.cost_usd,
            total_latency_ms=resp.latency_ms,
            inference_latency_ms=resp.latency_ms,
            wall_clock_ms=wall_clock_ms,
            total_prompt_tokens=resp.prompt_tokens,
            total_completion_tokens=resp.completion_tokens,
            total_llm_calls=1,
            judge_json_calls=0,
            judge_parse_fallbacks=0,
            early_stopped=False,
            stop_reason="single_model",
            metadata={"layers_executed": 1},
        )


class DenseMoARunner:
    """Classical Dense Mixture-of-Agents baseline (all N models in every proposer layer)."""

    def __init__(
        self,
        *,
        name: str = "dense_moa",
        client: LLMClient,
        registry: ModelRegistry,
        aggregator_model_id: str,
        num_proposer_layers: int = 2,
        temperature: float = 0.2,
        aggregator_temperature: float = 0.1,
    ) -> None:
        self.name = name
        self.client = client
        self.registry = registry
        self.aggregator_model_id = aggregator_model_id
        self.num_proposer_layers = max(1, num_proposer_layers)
        self.temperature = temperature
        self.aggregator_temperature = aggregator_temperature
        self.registry.get(aggregator_model_id)

    async def run(self, query: str) -> RoutingResult:
        t_wall_start = time.perf_counter()
        all_models = self.registry.model_ids
        uniform_scores = {m: 1.0 for m in all_models}

        layers: list[LayerTrace] = []
        prior_outputs: list[ProposerOutput] = []
        total_cost = 0.0
        total_inference_latency = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_calls = 0

        for layer_idx in range(1, self.num_proposer_layers + 1):
            t_layer_wall = time.perf_counter()
            messages = (
                build_layer1_messages(query, enable_self_assessment=False)
                if layer_idx == 1
                else build_intermediate_messages(
                    query,
                    prior_outputs,
                    enable_self_assessment=False,
                    enable_cross_assessment=False,
                )
            )

            async def _call(mid: str, msgs=messages, idx=layer_idx) -> ProposerOutput:
                r = await self.client.complete(
                    LLMRequest(
                        model_id=mid,
                        messages=msgs,
                        temperature=self.temperature,
                        metadata={"role": "dense_proposer", "layer": idx},
                    )
                )
                return ProposerOutput(
                    model_id=mid,
                    answer=r.text.strip(),
                    raw_text=r.text,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                    cost_usd=r.cost_usd,
                    latency_ms=r.latency_ms,
                )

            outputs = list(await asyncio.gather(*(_call(m) for m in all_models)))
            layer_wall_ms = (time.perf_counter() - t_layer_wall) * 1000.0
            layer_cost = sum(o.cost_usd for o in outputs)
            layer_latency = max((o.latency_ms for o in outputs), default=0.0)
            total_cost += layer_cost
            total_inference_latency += layer_latency
            total_prompt_tokens += sum(o.prompt_tokens for o in outputs)
            total_completion_tokens += sum(o.completion_tokens for o in outputs)
            total_calls += len(outputs)

            layers.append(
                LayerTrace(
                    layer_index=layer_idx,
                    scores_before=uniform_scores,
                    selected_models=list(all_models),
                    outputs=outputs,
                    scores_after=uniform_scores,
                    layer_cost_usd=layer_cost,
                    layer_latency_ms=layer_latency,
                    layer_wall_clock_ms=layer_wall_ms,
                )
            )
            prior_outputs = outputs

        agg_resp = await self.client.complete(
            LLMRequest(
                model_id=self.aggregator_model_id,
                messages=build_aggregator_messages(query, prior_outputs),
                temperature=self.aggregator_temperature,
                metadata={"role": "aggregator", "layer": self.num_proposer_layers + 1},
            )
        )
        total_cost += agg_resp.cost_usd
        total_inference_latency += agg_resp.latency_ms
        total_prompt_tokens += agg_resp.prompt_tokens
        total_completion_tokens += agg_resp.completion_tokens
        total_calls += 1
        wall_clock_ms = (time.perf_counter() - t_wall_start) * 1000.0

        return RoutingResult(
            strategy_name=self.name,
            query=query,
            final_answer=agg_resp.text.strip(),
            aggregator_model_id=self.aggregator_model_id,
            layers=layers,
            total_cost_usd=total_cost,
            total_latency_ms=total_inference_latency,
            inference_latency_ms=total_inference_latency,
            wall_clock_ms=wall_clock_ms,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_llm_calls=total_calls,
            judge_json_calls=0,
            judge_parse_fallbacks=0,
            early_stopped=False,
            stop_reason="dense_fixed_layers",
            metadata={"layers_executed": len(layers)},
        )


class SparseMoARunner:
    """Sparse MoA baseline with the same layer depth as DenseMoA and strictly fewer models/layer.

    Layer 1 invokes a tier-balanced sparse subset of ``models_per_layer`` (< N) proposers,
    then an external judge filters responses and prunes active proposers down to ``keep_k``
    for subsequent layers—avoiding dense all-N inference and avoiding redundant judging on
    the final layer when the response count is already <= ``keep_k``.
    """

    def __init__(
        self,
        *,
        name: str = "sparse_moa",
        client: LLMClient,
        registry: ModelRegistry,
        judge_model_id: str,
        aggregator_model_id: str,
        num_proposer_layers: int = 2,
        models_per_layer: int = 4,
        keep_k: int = 3,
        temperature: float = 0.2,
        aggregator_temperature: float = 0.1,
    ) -> None:
        self.name = name
        self.client = client
        self.registry = registry
        self.judge_model_id = judge_model_id
        self.aggregator_model_id = aggregator_model_id
        self.num_proposer_layers = max(1, num_proposer_layers)
        pool_size = len(registry)
        # Strictly fewer models per layer than DenseMoA whenever pool_size > 1.
        max_sparse = max(1, pool_size - 1)
        self.models_per_layer = max(1, min(models_per_layer, max_sparse))
        self.keep_k = max(1, min(keep_k, self.models_per_layer))
        self.temperature = temperature
        self.aggregator_temperature = aggregator_temperature
        self.registry.get(judge_model_id)
        self.registry.get(aggregator_model_id)

    def _select_initial_sparse_models(self) -> list[str]:
        """Select a deterministic tier-balanced subset of strictly fewer than N models."""
        buckets = [
            [m.id for m in self.registry.list_models(tier=ModelTier.STRONG)],
            [m.id for m in self.registry.list_models(tier=ModelTier.MID)],
            [m.id for m in self.registry.list_models(tier=ModelTier.SMALL)],
        ]
        selected: list[str] = []
        while len(selected) < self.models_per_layer and any(buckets):
            for bucket in buckets:
                if bucket and len(selected) < self.models_per_layer:
                    selected.append(bucket.pop(0))
        return selected

    async def run(self, query: str) -> RoutingResult:
        t_wall_start = time.perf_counter()
        all_models = self.registry.model_ids
        active_models = self._select_initial_sparse_models()

        layers: list[LayerTrace] = []
        filtered_outputs: list[ProposerOutput] = []
        total_cost = 0.0
        total_inference_latency = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_calls = 0
        judge_json_calls = 0
        judge_parse_fallbacks = 0

        for layer_idx in range(1, self.num_proposer_layers + 1):
            t_layer_wall = time.perf_counter()
            messages = (
                build_layer1_messages(query, enable_self_assessment=False)
                if layer_idx == 1
                else build_intermediate_messages(
                    query,
                    filtered_outputs,
                    enable_self_assessment=False,
                    enable_cross_assessment=False,
                )
            )

            async def _call(mid: str, msgs=messages, idx=layer_idx) -> ProposerOutput:
                r = await self.client.complete(
                    LLMRequest(
                        model_id=mid,
                        messages=msgs,
                        temperature=self.temperature,
                        metadata={"role": "sparse_proposer", "layer": idx},
                    )
                )
                return ProposerOutput(
                    model_id=mid,
                    answer=r.text.strip(),
                    raw_text=r.text,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                    cost_usd=r.cost_usd,
                    latency_ms=r.latency_ms,
                )

            outputs = list(await asyncio.gather(*(_call(m) for m in active_models)))
            layer_cost = sum(o.cost_usd for o in outputs)
            layer_latency = max((o.latency_ms for o in outputs), default=0.0)
            total_prompt_tokens += sum(o.prompt_tokens for o in outputs)
            total_completion_tokens += sum(o.completion_tokens for o in outputs)
            total_calls += len(outputs)

            # Judge filters outputs whenever pruning is needed (intermediate layers or > keep_k).
            needs_judge = len(outputs) > self.keep_k or (
                layer_idx < self.num_proposer_layers and len(outputs) > 1
            )
            if needs_judge:
                judge_resp = await self.client.complete(
                    LLMRequest(
                        model_id=self.judge_model_id,
                        messages=build_sparse_judge_messages(query, outputs, keep_k=self.keep_k),
                        temperature=0.0,
                        response_format_json=True,
                        metadata={"role": "sparse_judge", "layer": layer_idx},
                    )
                )
                layer_cost += judge_resp.cost_usd
                layer_latency += judge_resp.latency_ms
                total_prompt_tokens += judge_resp.prompt_tokens
                total_completion_tokens += judge_resp.completion_tokens
                total_calls += 1
                judge_json_calls += 1

                keep_indices, parse_fallback = self._parse_indices(
                    judge_resp.text, len(outputs), self.keep_k
                )
                if parse_fallback:
                    judge_parse_fallbacks += 1
                filtered_outputs = [outputs[i] for i in keep_indices]
                # Carry forward the winning sparse proposers into the next layer.
                active_models = [outputs[i].model_id for i in keep_indices]
            else:
                filtered_outputs = outputs

            layer_wall_ms = (time.perf_counter() - t_layer_wall) * 1000.0
            total_cost += layer_cost
            total_inference_latency += layer_latency

            score_map = {m: (1.0 if m in active_models else 0.0) for m in all_models}
            layers.append(
                LayerTrace(
                    layer_index=layer_idx,
                    scores_before=score_map,
                    selected_models=[o.model_id for o in outputs],
                    outputs=outputs,
                    scores_after=score_map,
                    layer_cost_usd=layer_cost,
                    layer_latency_ms=layer_latency,
                    layer_wall_clock_ms=layer_wall_ms,
                )
            )

        agg_resp = await self.client.complete(
            LLMRequest(
                model_id=self.aggregator_model_id,
                messages=build_aggregator_messages(query, filtered_outputs),
                temperature=self.aggregator_temperature,
                metadata={"role": "aggregator", "layer": self.num_proposer_layers + 1},
            )
        )
        total_cost += agg_resp.cost_usd
        total_inference_latency += agg_resp.latency_ms
        total_prompt_tokens += agg_resp.prompt_tokens
        total_completion_tokens += agg_resp.completion_tokens
        total_calls += 1
        wall_clock_ms = (time.perf_counter() - t_wall_start) * 1000.0

        return RoutingResult(
            strategy_name=self.name,
            query=query,
            final_answer=agg_resp.text.strip(),
            aggregator_model_id=self.aggregator_model_id,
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
            early_stopped=False,
            stop_reason="sparse_fixed_layers",
            metadata={"layers_executed": len(layers)},
        )

    @staticmethod
    def _parse_indices(raw_text: str, total: int, keep_k: int) -> tuple[list[int], bool]:
        try:
            obj = json.loads(raw_text)
            indices = [
                int(i) for i in obj.get("selected_indices", []) if 0 <= int(i) < total
            ]
            if indices:
                return list(dict.fromkeys(indices))[:keep_k], False
        except Exception:
            pass
        return list(range(min(keep_k, total))), True
