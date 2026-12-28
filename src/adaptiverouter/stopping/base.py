"""Decoupled early-stopping policy protocol.

Implement EarlyStoppingPolicy to inject custom stopping heuristics (e.g., semantic
agreement, token-entropy gating, SLA latency budgets, or conformal bounds) without
modifying the router orchestrator.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from adaptiverouter.types import RoutingState, StopDecision


@runtime_checkable
class EarlyStoppingPolicy(Protocol):
    """Determines whether collaborative routing should proceed to final aggregation."""

    def evaluate(self, state: RoutingState) -> StopDecision:
        """Inspect current routing state and decide whether to stop adding layers."""
        ...
