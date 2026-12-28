"""PyTorch dual contrastive loss (sample-LLM + sample-sample) for scorer training.

Implements Equations 11–13 from arXiv:2601.18130 in FP32/FP16-safe PyTorch so it
trains reliably on both NVIDIA T4 GPUs (no bfloat16) and Apple Silicon MPS/CPU.
"""

from __future__ import annotations

from typing import Any


def sample_llm_contrastive_loss(
    sim_qm: Any,
    target_scores: Any,
    *,
    top_k_pos: int = 2,
    top_k_neg: int = 2,
    temperature: float = 0.25,
) -> Any:
    """Equation 11: Pull query embedding toward top-K+ models and away from bottom-K- models."""
    import torch
    import torch.nn.functional as F

    batch_size, num_models = sim_qm.shape
    eff_pos = max(1, min(top_k_pos, num_models - 1))
    eff_neg = max(1, min(top_k_neg, num_models - eff_pos))

    order = torch.argsort(target_scores, dim=1)
    neg_idx = order[:, :eff_neg]
    pos_idx = order[:, -eff_pos:]

    scaled = sim_qm.float() / temperature
    losses = []
    for p_col in range(eff_pos):
        pos_j = pos_idx[:, p_col : p_col + 1]  # [B, 1]
        pos_logit = torch.gather(scaled, 1, pos_j)  # [B, 1]
        neg_logits = torch.gather(scaled, 1, neg_idx)  # [B, K-]
        logits = torch.cat([pos_logit, neg_logits], dim=1)  # [B, 1 + K-]
        labels = torch.zeros(batch_size, dtype=torch.long, device=sim_qm.device)
        losses.append(F.cross_entropy(logits, labels))
    return torch.stack(losses).mean()


def sample_sample_contrastive_loss(
    query_embeddings: Any,
    cluster_ids: Any,
    *,
    temperature: float = 0.25,
) -> Any:
    """Equation 12: Pull same-cluster queries together and push different clusters apart."""
    import torch

    q = query_embeddings.float()
    sim = (q @ q.T) / temperature  # [B, B]
    batch_size = q.shape[0]
    if batch_size < 2:
        return torch.tensor(0.0, device=q.device)

    eye = torch.eye(batch_size, dtype=torch.bool, device=q.device)
    same_cluster = (cluster_ids.unsqueeze(1) == cluster_ids.unsqueeze(0)) & (~eye)
    diff_cluster = cluster_ids.unsqueeze(1) != cluster_ids.unsqueeze(0)

    losses = []
    for i in range(batch_size):
        pos_mask = same_cluster[i]
        neg_mask = diff_cluster[i]
        if not bool(pos_mask.any()) or not bool(neg_mask.any()):
            continue
        pos_sims = sim[i, pos_mask]
        neg_sims = sim[i, neg_mask]
        # Log-sum-exp formulation over all in-cluster positives vs out-cluster negatives.
        for p_val in pos_sims:
            denom = torch.logsumexp(torch.cat([p_val.unsqueeze(0), neg_sims]), dim=0)
            losses.append(-(p_val - denom))

    if not losses:
        return torch.tensor(0.0, device=q.device)
    return torch.stack(losses).mean()


def dual_contrastive_loss(
    query_embeddings: Any,
    sim_qm: Any,
    pred_logits: Any,
    target_scores: Any,
    cluster_ids: Any,
    *,
    alpha: float = 0.2,
    beta_bce: float = 0.5,
    top_k_pos: int = 2,
    top_k_neg: int = 2,
    temperature: float = 0.25,
) -> tuple[Any, dict[str, float]]:
    """Combined Eq. 13 loss plus optional BCE calibration term."""
    import torch.nn.functional as F

    l_sl = sample_llm_contrastive_loss(
        sim_qm,
        target_scores,
        top_k_pos=top_k_pos,
        top_k_neg=top_k_neg,
        temperature=temperature,
    )
    l_ss = sample_sample_contrastive_loss(
        query_embeddings,
        cluster_ids,
        temperature=temperature,
    )
    l_bce = F.binary_cross_entropy_with_logits(pred_logits.float(), target_scores.float())
    total = l_sl + alpha * l_ss + beta_bce * l_bce
    return total, {
        "total_loss": float(total.detach().cpu()),
        "sample_llm_loss": float(l_sl.detach().cpu()),
        "sample_sample_loss": float(l_ss.detach().cpu()),
        "bce_loss": float(l_bce.detach().cpu()),
    }
