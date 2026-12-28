"""Decoupled model quality, cost, latency (mean + p95), and reliability priors providers.

The PriorsProvider protocol allows users to swap static YAML registry priors for
live telemetry trackers, domain-conditioned priors, or external SLA feeds without
modifying any ranking or routing code.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from adaptiverouter.types import ModelPrior, ModelSpec


@runtime_checkable
class PriorsProvider(Protocol):
    """Supplies operational priors (quality, cost, latency, reliability) for candidate models."""

    def get_prior(self, model_id: str) -> ModelPrior:
        """Return current prior for a single model."""
        ...

    def get_all_priors(self, model_ids: Sequence[str] | None = None) -> dict[str, ModelPrior]:
        """Return priors keyed by model_id."""
        ...

    def observe(
        self,
        model_id: str,
        *,
        latency_ms: float | None = None,
        quality_score: float | None = None,
        success: bool | None = None,
    ) -> None:
        """Optionally update internal estimates with live execution telemetry."""
        ...


class StaticRegistryPriors:
    """Serves fixed priors directly from the configured ModelSpec catalog."""

    def __init__(self, models: Sequence[ModelSpec]) -> None:
        self._priors: dict[str, ModelPrior] = {
            m.id: ModelPrior(
                model_id=m.id,
                quality_prior=m.quality_prior,
                input_cost_per_1m=m.input_cost_per_1m,
                output_cost_per_1m=m.output_cost_per_1m,
                latency_prior_ms=m.latency_prior_ms,
                p95_latency_ms=m.latency_prior_ms,
                reliability_rate=1.0,
                observations=0,
            )
            for m in models
        }

    def get_prior(self, model_id: str) -> ModelPrior:
        if model_id not in self._priors:
            raise KeyError(f"Unknown model_id in priors: {model_id}")
        return self._priors[model_id]

    def get_all_priors(self, model_ids: Sequence[str] | None = None) -> dict[str, ModelPrior]:
        if model_ids is None:
            return dict(self._priors)
        return {mid: self.get_prior(mid) for mid in model_ids}

    def observe(
        self,
        model_id: str,
        *,
        latency_ms: float | None = None,
        quality_score: float | None = None,
        success: bool | None = None,
    ) -> None:
        """No-op for static priors."""
        return None


class TelemetryEMAPriors:
    """Tracks live latency and quality priors using an Exponential Moving Average."""

    def __init__(
        self,
        models: Sequence[ModelSpec],
        *,
        latency_alpha: float = 0.25,
        quality_alpha: float = 0.15,
        reliability_alpha: float = 0.20,
    ) -> None:
        if not (0.0 < latency_alpha <= 1.0):
            raise ValueError("latency_alpha must be in (0, 1]")
        if not (0.0 < quality_alpha <= 1.0):
            raise ValueError("quality_alpha must be in (0, 1]")
        self._latency_alpha = latency_alpha
        self._quality_alpha = quality_alpha
        self._reliability_alpha = reliability_alpha
        self._priors: dict[str, ModelPrior] = {
            m.id: ModelPrior(
                model_id=m.id,
                quality_prior=m.quality_prior,
                input_cost_per_1m=m.input_cost_per_1m,
                output_cost_per_1m=m.output_cost_per_1m,
                latency_prior_ms=m.latency_prior_ms,
                p95_latency_ms=m.latency_prior_ms,
                reliability_rate=1.0,
                observations=0,
            )
            for m in models
        }

    def get_prior(self, model_id: str) -> ModelPrior:
        if model_id not in self._priors:
            raise KeyError(f"Unknown model_id in priors: {model_id}")
        return self._priors[model_id]

    def get_all_priors(self, model_ids: Sequence[str] | None = None) -> dict[str, ModelPrior]:
        if model_ids is None:
            return dict(self._priors)
        return {mid: self.get_prior(mid) for mid in model_ids}

    def observe(
        self,
        model_id: str,
        *,
        latency_ms: float | None = None,
        quality_score: float | None = None,
        success: bool | None = None,
    ) -> None:
        if model_id not in self._priors:
            return
        cur = self._priors[model_id]
        new_lat = cur.latency_prior_ms
        new_qual = cur.quality_prior
        new_rel = cur.reliability_rate
        if latency_ms is not None and latency_ms > 0:
            new_lat = (
                (1.0 - self._latency_alpha) * cur.latency_prior_ms
                + self._latency_alpha * latency_ms
            )
        if quality_score is not None:
            clamped = max(0.0, min(1.0, quality_score))
            new_qual = (
                (1.0 - self._quality_alpha) * cur.quality_prior
                + self._quality_alpha * clamped
            )
        if success is not None:
            s_val = 1.0 if success else 0.0
            new_rel = (
                (1.0 - self._reliability_alpha) * cur.reliability_rate
                + self._reliability_alpha * s_val
            )
        self._priors[model_id] = cur.model_copy(
            update={
                "latency_prior_ms": new_lat,
                "p95_latency_ms": new_lat,
                "quality_prior": new_qual,
                "reliability_rate": new_rel,
                "observations": cur.observations + 1,
            }
        )


class AdaptiveTelemetryPriors:
    """Sliding-window tail-latency (mean + p95), reliability, and quality tracker.

    Uses Bayesian shrinkage toward static catalog priors (`prior_strength` pseudo-counts)
    so cold-start routing stays smooth and a single transient spike doesn't permanently
    blacklist a model, while chronic 12–24s tail stragglers are reliably demoted.
    Supports JSON persistence across runs with optional decay.
    """

    def __init__(
        self,
        models: Sequence[ModelSpec],
        *,
        window_size: int = 30,
        prior_strength: float = 3.0,
        quality_alpha: float = 0.20,
        reliability_alpha: float = 0.20,
    ) -> None:
        self._window_size = max(5, window_size)
        self._prior_strength = max(0.5, prior_strength)
        self._quality_alpha = quality_alpha
        self._reliability_alpha = reliability_alpha

        self._base_specs: dict[str, ModelSpec] = {m.id: m for m in models}
        self._latency_windows: dict[str, deque[float]] = {
            m.id: deque(maxlen=self._window_size) for m in models
        }
        self._priors: dict[str, ModelPrior] = {
            m.id: ModelPrior(
                model_id=m.id,
                quality_prior=m.quality_prior,
                input_cost_per_1m=m.input_cost_per_1m,
                output_cost_per_1m=m.output_cost_per_1m,
                latency_prior_ms=m.latency_prior_ms,
                p95_latency_ms=m.latency_prior_ms,
                reliability_rate=1.0,
                observations=0,
            )
            for m in models
        }

    def get_prior(self, model_id: str) -> ModelPrior:
        if model_id not in self._priors:
            raise KeyError(f"Unknown model_id in priors: {model_id}")
        return self._priors[model_id]

    def get_all_priors(self, model_ids: Sequence[str] | None = None) -> dict[str, ModelPrior]:
        if model_ids is None:
            return dict(self._priors)
        return {mid: self.get_prior(mid) for mid in model_ids}

    def _recompute_latency(self, model_id: str) -> tuple[float, float]:
        base_lat = self._base_specs[model_id].latency_prior_ms
        win = self._latency_windows[model_id]
        n = len(win)
        if n == 0:
            return base_lat, base_lat
        arr = np.asarray(win, dtype=np.float64)
        obs_mean = float(np.mean(arr))
        obs_p95 = float(np.percentile(arr, 95)) if n >= 2 else obs_mean
        w_obs = n / (n + self._prior_strength)
        shrunk_mean = (1.0 - w_obs) * base_lat + w_obs * obs_mean
        shrunk_p95 = (1.0 - w_obs) * base_lat + w_obs * obs_p95
        return shrunk_mean, max(shrunk_mean, shrunk_p95)

    def observe(
        self,
        model_id: str,
        *,
        latency_ms: float | None = None,
        quality_score: float | None = None,
        success: bool | None = None,
    ) -> None:
        if model_id not in self._priors:
            return
        cur = self._priors[model_id]
        if latency_ms is not None and latency_ms > 0:
            self._latency_windows[model_id].append(float(latency_ms))
        mean_lat, p95_lat = self._recompute_latency(model_id)

        new_qual = cur.quality_prior
        if quality_score is not None:
            clamped = max(0.0, min(1.0, float(quality_score)))
            new_qual = (
                (1.0 - self._quality_alpha) * cur.quality_prior
                + self._quality_alpha * clamped
            )

        new_rel = cur.reliability_rate
        if success is not None:
            s_val = 1.0 if success else 0.0
            new_rel = (
                (1.0 - self._reliability_alpha) * cur.reliability_rate
                + self._reliability_alpha * s_val
            )

        self._priors[model_id] = cur.model_copy(
            update={
                "latency_prior_ms": round(mean_lat, 2),
                "p95_latency_ms": round(p95_lat, 2),
                "quality_prior": round(new_qual, 4),
                "reliability_rate": round(new_rel, 4),
                "observations": cur.observations + 1,
            }
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "window_size": self._window_size,
            "prior_strength": self._prior_strength,
            "models": {
                mid: {
                    "latencies": list(self._latency_windows[mid]),
                    "quality_prior": self._priors[mid].quality_prior,
                    "reliability_rate": self._priors[mid].reliability_rate,
                    "observations": self._priors[mid].observations,
                }
                for mid in self._priors
            },
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        models: Sequence[ModelSpec],
        *,
        decay_toward_base: float = 0.15,
    ) -> AdaptiveTelemetryPriors:
        """Reload persisted telemetry with gentle decay toward base priors so traffic shifts recover."""
        inst = cls(models)
        p = Path(path)
        if not p.exists():
            return inst
        raw = json.loads(p.read_text(encoding="utf-8"))
        saved_models = raw.get("models", {})
        for mid, state in saved_models.items():
            if mid not in inst._priors:
                continue
            base = inst._base_specs[mid]
            for lat in state.get("latencies", [])[-inst._window_size :]:
                inst._latency_windows[mid].append(float(lat))
            mean_lat, p95_lat = inst._recompute_latency(mid)
            saved_q = float(state.get("quality_prior", base.quality_prior))
            saved_r = float(state.get("reliability_rate", 1.0))
            decayed_q = (1.0 - decay_toward_base) * saved_q + decay_toward_base * base.quality_prior
            decayed_r = (1.0 - decay_toward_base) * saved_r + decay_toward_base * 1.0
            inst._priors[mid] = inst._priors[mid].model_copy(
                update={
                    "latency_prior_ms": round(mean_lat, 2),
                    "p95_latency_ms": round(p95_lat, 2),
                    "quality_prior": round(decayed_q, 4),
                    "reliability_rate": round(decayed_r, 4),
                    "observations": int(state.get("observations", 0)),
                }
            )
        return inst
