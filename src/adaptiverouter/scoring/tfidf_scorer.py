"""Fast local CPU bi-encoder query scorer using TF-IDF + structural complexity + matrix factorization.

Implements the paper's embedding-similarity scoring head:
    s_j = sigmoid(E(x)^T k_j + b_j)
trained with dual contrastive loss (sample-LLM + sample-sample) plus BCE calibration,
augmented with structural query-complexity features and an OOV safeguard so short unseen
queries do not collapse into heavy-model bias.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from adaptiverouter.registry import ModelRegistry
from adaptiverouter.scoring.complexity import (
    estimate_query_complexity,
    extract_structural_features,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _l2_normalize(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, eps)


class PriorFallbackScorer:
    """Zero-training fallback scorer combining registry quality priors and keyword hints."""

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    def score(self, query: str, model_ids: Sequence[str]) -> dict[str, float]:
        from adaptiverouter.clients.mock import infer_domain

        domain = infer_domain(query)
        complexity = estimate_query_complexity(query)
        scores: dict[str, float] = {}
        for mid in model_ids:
            spec = self._registry.get(mid)
            prior = self._registry.get_prior(mid).quality_prior
            bonus = 0.08 if domain in spec.domains else -0.04
            if complexity <= 0.25 and spec.tier.value == "small":
                bonus += 0.22
            scores[mid] = float(max(0.05, min(0.95, prior + bonus)))
        return scores


class TfidfBiEncoderScorer:
    """Lightweight CPU bi-encoder predicting per-model scores without pre-inference.

    Query representation:
        phi(x) = [Tfidf(x), w_struct * StructFeatures(x)]
        h(x)   = L2Norm(phi(x) @ W_proj)  in R^d
    Model representation:
        k_j in R^d, b_j in R  for each model M_j in the pool
    Score prediction:
        s_j = sigmoid(scale * (h(x)^T k_j) + b_j)
    """

    def __init__(
        self,
        model_ids: Sequence[str],
        *,
        embedding_dim: int = 64,
        max_features: int = 1500,
        ngram_range: tuple[int, int] = (1, 2),
        struct_weight: float = 1.1,
        seed: int = 42,
    ) -> None:
        self.model_ids = list(model_ids)
        self.embedding_dim = embedding_dim
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.struct_weight = struct_weight
        self.seed = seed

        self._vectorizer: TfidfVectorizer | None = None
        self._w_proj: np.ndarray | None = None  # [V + S, d]
        self._k_models: np.ndarray | None = None  # [N, d]
        self._b_models: np.ndarray | None = None  # [N]
        self._simple_means: np.ndarray | None = None  # [N] OOV simple-query anchor
        self._use_struct_features: bool = True
        self._logit_scale: float = 4.0

    @property
    def is_fitted(self) -> bool:
        return self._vectorizer is not None and self._w_proj is not None

    def _featurize(self, queries: Sequence[str], *, fit: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if fit:
            self._vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                sublinear_tf=True,
                strip_accents="unicode",
                lowercase=True,
            )
            x_tfidf = self._vectorizer.fit_transform(queries).toarray().astype(np.float64)
        else:
            assert self._vectorizer is not None
            x_tfidf = self._vectorizer.transform(queries).toarray().astype(np.float64)

        tfidf_norms = np.linalg.norm(x_tfidf, axis=1)
        if not self._use_struct_features:
            return x_tfidf, tfidf_norms

        x_struct = np.vstack([extract_structural_features(q) for q in queries])
        x_combined = np.hstack([x_tfidf, self.struct_weight * x_struct])
        return x_combined, tfidf_norms

    def fit(
        self,
        queries: Sequence[str],
        score_matrix: np.ndarray,
        *,
        epochs: int = 180,
        lr: float = 0.08,
        weight_decay: float = 1e-4,
        alpha_sample_sample: float = 0.2,
        beta_bce: float = 0.6,
        num_clusters: int = 6,
        top_k_pos: int = 2,
        top_k_neg: int = 2,
        temperature: float = 0.25,
    ) -> dict[str, float]:
        """Train the bi-encoder with dual contrastive loss + BCE score calibration."""
        if len(queries) != score_matrix.shape[0]:
            raise ValueError("Number of queries must match score_matrix rows.")
        if len(self.model_ids) != score_matrix.shape[1]:
            raise ValueError("Number of model_ids must match score_matrix columns.")

        rng = np.random.default_rng(self.seed)
        self._use_struct_features = True
        x_feat, _ = self._featurize(queries, fit=True)
        n_samples, feat_dim = x_feat.shape
        n_models = len(self.model_ids)

        # Compute simple-query empirical anchor strictly from is_simple==1 queries.
        simple_mask = np.asarray(
            [extract_structural_features(q)[7] > 0.5 for q in queries],
            dtype=bool,
        )
        if np.any(simple_mask):
            self._simple_means = np.mean(score_matrix[simple_mask], axis=0)
        else:
            self._simple_means = np.full(n_models, float(np.mean(score_matrix)), dtype=np.float64)

        eff_dim = min(self.embedding_dim, max(8, feat_dim))
        self.embedding_dim = eff_dim
        self._w_proj = rng.normal(0.0, 1.0 / np.sqrt(feat_dim), size=(feat_dim, eff_dim))
        self._k_models = rng.normal(0.0, 1.0 / np.sqrt(eff_dim), size=(n_models, eff_dim))
        self._b_models = np.zeros(n_models, dtype=np.float64)

        eff_clusters = max(2, min(num_clusters, n_samples // 2))
        kmeans = KMeans(n_clusters=eff_clusters, random_state=self.seed, n_init="auto")
        cluster_ids = kmeans.fit_predict(x_feat)
        cluster_members: dict[int, np.ndarray] = {
            c: np.where(cluster_ids == c)[0] for c in range(eff_clusters)
        }

        eff_pos = max(1, min(top_k_pos, n_models - 1))
        eff_neg = max(1, min(top_k_neg, n_models - eff_pos))
        sorted_idx = np.argsort(score_matrix, axis=1)
        neg_indices = sorted_idx[:, :eff_neg]
        pos_indices = sorted_idx[:, -eff_pos:]

        params = [self._w_proj, self._k_models, self._b_models]
        m_state = [np.zeros_like(p) for p in params]
        v_state = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        final_loss = 0.0
        final_sl_loss = 0.0
        final_ss_loss = 0.0
        final_bce_loss = 0.0

        for step in range(1, epochs + 1):
            z_raw = x_feat @ self._w_proj
            z_norm = np.maximum(np.linalg.norm(z_raw, axis=1, keepdims=True), 1e-8)
            z = z_raw / z_norm

            k_norm = np.maximum(np.linalg.norm(self._k_models, axis=1, keepdims=True), 1e-8)
            k_unit = self._k_models / k_norm

            sim_qm = z @ k_unit.T
            logits = self._logit_scale * sim_qm + self._b_models[None, :]
            preds = _sigmoid(logits)

            # 1) BCE calibration loss.
            bce_loss = -np.mean(
                score_matrix * np.log(np.clip(preds, 1e-7, 1.0))
                + (1.0 - score_matrix) * np.log(np.clip(1.0 - preds, 1e-7, 1.0))
            )
            d_logits_bce = (preds - score_matrix) / float(n_samples * n_models)
            d_sim_qm = beta_bce * self._logit_scale * d_logits_bce
            grad_b = beta_bce * np.sum(d_logits_bce, axis=0)

            # 2) Sample-LLM contrastive loss (Eq. 11) — skip queries where all models perform
            # equally well (e.g. easy queries where every tier scores ~0.95) so small models are
            # not artificially pushed down as false negatives.
            sl_loss = 0.0
            d_sim_sl = np.zeros_like(sim_qm)
            inv_temp = 1.0 / temperature
            active_sl_rows = 0
            for i in range(n_samples):
                if float(np.max(score_matrix[i]) - np.min(score_matrix[i])) < 0.12:
                    continue
                active_sl_rows += 1
                neg_idx = neg_indices[i]
                neg_scores = sim_qm[i, neg_idx] * inv_temp
                for pos_j in pos_indices[i]:
                    pos_s = sim_qm[i, pos_j] * inv_temp
                    all_s = np.concatenate([[pos_s], neg_scores])
                    max_s = np.max(all_s)
                    exp_s = np.exp(all_s - max_s)
                    probs = exp_s / np.sum(exp_s)
                    sl_loss += -np.log(max(probs[0], 1e-12))

                    scale = inv_temp / float(n_samples * eff_pos)
                    d_sim_sl[i, pos_j] += (probs[0] - 1.0) * scale
                    d_sim_sl[i, neg_idx] += probs[1:] * scale
            if active_sl_rows > 0:
                sl_loss /= float(active_sl_rows * eff_pos)
            d_sim_qm += d_sim_sl

            grad_z = d_sim_qm @ k_unit
            grad_k_unit = d_sim_qm.T @ z

            # 3) Sample-Sample contrastive loss (Eq. 12).
            ss_loss = 0.0
            if alpha_sample_sample > 0.0 and n_samples >= 4:
                sim_qq = (z @ z.T) * inv_temp
                d_z_ss = np.zeros_like(z)
                valid_count = 0
                for i in range(n_samples):
                    c = int(cluster_ids[i])
                    same = cluster_members[c]
                    same_others = same[same != i]
                    diff = np.where(cluster_ids != c)[0]
                    if len(same_others) == 0 or len(diff) == 0:
                        continue
                    pos_i = int(rng.choice(same_others))
                    neg_is = diff if len(diff) <= 8 else rng.choice(diff, size=8, replace=False)

                    cand_idx = np.concatenate([[pos_i], neg_is])
                    cand_s = sim_qq[i, cand_idx]
                    max_s = np.max(cand_s)
                    exp_s = np.exp(cand_s - max_s)
                    probs = exp_s / np.sum(exp_s)
                    ss_loss += -np.log(max(probs[0], 1e-12))
                    valid_count += 1

                    coeff = alpha_sample_sample * inv_temp / float(n_samples)
                    d_cand = probs.copy()
                    d_cand[0] -= 1.0
                    d_z_ss[i] += coeff * (d_cand @ z[cand_idx])
                    d_z_ss[cand_idx] += coeff * np.outer(d_cand, z[i])

                if valid_count > 0:
                    ss_loss /= float(valid_count)
                grad_z += d_z_ss

            z_dot = np.sum(grad_z * z, axis=1, keepdims=True)
            grad_z_raw = (grad_z - z * z_dot) / z_norm
            grad_w = x_feat.T @ grad_z_raw + weight_decay * self._w_proj

            k_dot = np.sum(grad_k_unit * k_unit, axis=1, keepdims=True)
            grad_k = (grad_k_unit - k_unit * k_dot) / k_norm + weight_decay * self._k_models

            grads = [grad_w, grad_k, grad_b]
            for idx, (p, g) in enumerate(zip(params, grads, strict=True)):
                m_state[idx] = beta1 * m_state[idx] + (1.0 - beta1) * g
                v_state[idx] = beta2 * v_state[idx] + (1.0 - beta2) * (g * g)
                m_hat = m_state[idx] / (1.0 - beta1**step)
                v_hat = v_state[idx] / (1.0 - beta2**step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

            final_sl_loss = float(sl_loss)
            final_ss_loss = float(ss_loss)
            final_bce_loss = float(bce_loss)
            final_loss = (
                final_sl_loss + alpha_sample_sample * final_ss_loss + beta_bce * final_bce_loss
            )

        return {
            "total_loss": final_loss,
            "sample_llm_loss": final_sl_loss,
            "sample_sample_loss": final_ss_loss,
            "bce_loss": final_bce_loss,
        }

    def score(self, query: str, model_ids: Sequence[str]) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("TfidfBiEncoderScorer must be fitted or loaded before scoring.")
        assert self._w_proj is not None
        assert self._k_models is not None
        assert self._b_models is not None

        x, tfidf_norms = self._featurize([query], fit=False)
        z = _l2_normalize(x @ self._w_proj)
        k_unit = _l2_normalize(self._k_models)
        logits = self._logit_scale * (z @ k_unit.T)[0] + self._b_models
        probs = _sigmoid(logits)

        # Low-complexity / OOV safeguard: simple factual & arithmetic queries anchor
        # toward empirical simple-query competence so heavy-model bias on hard domains does
        # not suppress small models on trivial inputs.
        if self._simple_means is not None and extract_structural_features(query)[7] > 0.5:
            anchor_weight = 0.65 if tfidf_norms[0] < 0.35 else 0.50
            probs = (1.0 - anchor_weight) * probs + anchor_weight * self._simple_means

        prob_map = {mid: float(probs[idx]) for idx, mid in enumerate(self.model_ids)}
        mean_prob = float(np.mean(probs))
        return {mid: prob_map.get(mid, mean_prob) for mid in model_ids}

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted TfidfBiEncoderScorer.")
        assert self._vectorizer is not None
        assert self._w_proj is not None
        assert self._k_models is not None
        assert self._b_models is not None

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "backend": "tfidf",
            "model_ids": self.model_ids,
            "embedding_dim": self.embedding_dim,
            "max_features": self.max_features,
            "ngram_range": list(self.ngram_range),
            "struct_weight": self.struct_weight,
            "use_struct_features": self._use_struct_features,
            "logit_scale": self._logit_scale,
            "vocabulary": {k: int(v) for k, v in self._vectorizer.vocabulary_.items()},
            "idf": self._vectorizer.idf_.tolist(),
            "w_proj": self._w_proj.tolist(),
            "k_models": self._k_models.tolist(),
            "b_models": self._b_models.tolist(),
            "simple_means": (
                self._simple_means.tolist() if self._simple_means is not None else None
            ),
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TfidfBiEncoderScorer:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        scorer = cls(
            model_ids=raw["model_ids"],
            embedding_dim=int(raw["embedding_dim"]),
            max_features=int(raw["max_features"]),
            ngram_range=(int(raw["ngram_range"][0]), int(raw["ngram_range"][1])),
            struct_weight=float(raw.get("struct_weight", 0.75)),
        )
        vec = TfidfVectorizer(
            max_features=scorer.max_features,
            ngram_range=scorer.ngram_range,
            sublinear_tf=True,
            strip_accents="unicode",
            lowercase=True,
        )
        vec.vocabulary_ = {k: int(v) for k, v in raw["vocabulary"].items()}
        vec.idf_ = np.asarray(raw["idf"], dtype=np.float64)
        from scipy.sparse import diags

        n_feat = len(vec.idf_)
        vec._tfidf._idf_diag = diags(vec.idf_, offsets=0, shape=(n_feat, n_feat), format="csr")
        vec.fixed_vocabulary_ = True

        scorer._vectorizer = vec
        scorer._w_proj = np.asarray(raw["w_proj"], dtype=np.float64)
        scorer._k_models = np.asarray(raw["k_models"], dtype=np.float64)
        scorer._b_models = np.asarray(raw["b_models"], dtype=np.float64)
        scorer._use_struct_features = bool(
            raw.get("use_struct_features", scorer._w_proj.shape[0] > n_feat)
        )
        scorer._logit_scale = float(raw.get("logit_scale", 4.0))
        if raw.get("simple_means") is not None:
            scorer._simple_means = np.asarray(raw["simple_means"], dtype=np.float64)
        return scorer
