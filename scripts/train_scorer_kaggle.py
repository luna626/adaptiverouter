#!/usr/bin/env python3
"""Train the transformer bi-encoder query scorer (e.g. mDeBERTaV3-base) on Kaggle T4 x2 or Mac MPS.

Hardware notes:
- NVIDIA T4 GPUs do NOT support native bfloat16. This script strictly uses FP16 AMP
  (`torch.cuda.amp.autocast(dtype=torch.float16)` + `GradScaler`) on CUDA and FP32 on MPS/CPU.
- Automatically leverages `nn.DataParallel` when 2x T4 GPUs are available on Kaggle.
- Exports portable FP32 head weights + HF encoder directory that load directly on Apple Silicon macOS.

Example usage (Kaggle Notebook cell or local Mac with `pip install -e '.[ml]'`):
    python scripts/train_scorer_kaggle.py \
        --dataset data/calibration_queries.jsonl \
        --models-config configs/models.yaml \
        --backbone microsoft/mdeberta-v3-base \
        --output-dir artifacts/scorer_mdeberta \
        --epochs 8 \
        --batch-size 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, Dataset

from adaptiverouter.config import load_app_config
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.scoring.base import evaluate_scorer_predictions
from adaptiverouter.scoring.transformer_scorer import TransformerBiEncoderScorer
from adaptiverouter.training.losses import dual_contrastive_loss
from adaptiverouter.training.trainer import (
    ScorerTrainingExample,
    build_synthetic_calibration_dataset,
    load_training_examples,
)


class _QueryScoreDataset(Dataset):
    def __init__(
        self,
        examples: list[ScorerTrainingExample],
        model_ids: list[str],
        cluster_ids: np.ndarray,
    ) -> None:
        self.queries = [ex.query for ex in examples]
        self.scores = np.asarray(
            [[ex.scores.get(mid, 0.5) for mid in model_ids] for ex in examples],
            dtype=np.float32,
        )
        self.clusters = cluster_ids.astype(np.int64)

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int):
        return self.queries[idx], self.scores[idx], self.clusters[idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train transformer bi-encoder query scorer.")
    parser.add_argument("--dataset", type=Path, default=Path("data/calibration_queries.jsonl"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--router-config", type=Path, default=Path("configs/router.yaml"))
    parser.add_argument("--backbone", type=str, default="microsoft/mdeberta-v3-base")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/scorer_mdeberta"))
    parser.add_argument("--embedding-dim", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--beta-bce", type=float, default=0.5)
    parser.add_argument("--num-clusters", type=int, default=6)
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 mixed precision on CUDA (T4 safe).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_app_config(args.models_config, args.router_config)
    registry = ModelRegistry(cfg.models)
    model_ids = registry.model_ids

    raw_rows = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if raw_rows and "scores" in raw_rows[0]:
        examples = load_training_examples(args.dataset)
    else:
        tuples = [
            (str(r["query"]), str(r.get("domain", "general")), float(r.get("difficulty", 0.3)))
            for r in raw_rows
        ]
        examples = build_synthetic_calibration_dataset(tuples, registry, seed=args.seed)

    # K-means clustering over TF-IDF representations for sample-sample contrastive positives.
    vec = TfidfVectorizer(max_features=2000, sublinear_tf=True)
    x_tfidf = vec.fit_transform([ex.query for ex in examples])
    eff_clusters = max(2, min(args.num_clusters, len(examples) // 2))
    clusters = KMeans(n_clusters=eff_clusters, random_state=args.seed, n_init="auto").fit_predict(x_tfidf)

    # Stratified 80/20 split by domain so every domain is present in both train and validation.
    train_indices: list[int] = []
    val_indices: list[int] = []
    by_domain: dict[str, list[int]] = {}
    for idx, ex in enumerate(examples):
        by_domain.setdefault(ex.domain, []).append(idx)
    for _dom, idxs in sorted(by_domain.items()):
        cut = max(1, int(len(idxs) * 0.8))
        train_indices.extend(idxs[:cut])
        val_indices.extend(idxs[cut:])
    if not val_indices:
        val_indices = train_indices

    train_ds = _QueryScoreDataset(
        [examples[i] for i in train_indices],
        model_ids,
        clusters[train_indices],
    )
    val_examples = [examples[i] for i in val_indices]

    scorer = TransformerBiEncoderScorer(
        model_ids=model_ids,
        backbone_name=args.backbone,
        embedding_dim=args.embedding_dim,
        device="auto",
    )
    device = scorer.device
    use_fp16 = bool(args.fp16 and device == "cuda")
    print(f"Training {args.backbone} on device={device} (fp16={use_fp16}, gpus={torch.cuda.device_count()})")

    encoder = scorer.encoder
    if device == "cuda" and torch.cuda.device_count() > 1:
        encoder = torch.nn.DataParallel(encoder)

    params = list(encoder.parameters()) + list(scorer.head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if device == "cuda" else None

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        scorer.head.train()
        running_loss = 0.0
        steps = 0

        for queries, target_scores, cluster_ids in loader:
            batch = scorer.tokenizer(
                list(queries),
                padding=True,
                truncation=True,
                max_length=scorer.max_length,
                return_tensors="pt",
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            target_t = target_scores.to(device)
            cluster_t = cluster_ids.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                out = encoder(**batch)
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                q_emb = scorer.head.project_query(pooled)
                sim_qm = scorer.head.similarity(q_emb)
                logits = scorer.head.predict_logits(q_emb)
                loss, metrics = dual_contrastive_loss(
                    q_emb,
                    sim_qm,
                    logits,
                    target_t,
                    cluster_t,
                    alpha=args.alpha,
                    beta_bce=args.beta_bce,
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += metrics["total_loss"]
            steps += 1

        print(f"Epoch {epoch}/{args.epochs} | train_loss={running_loss / max(steps, 1):.4f}")

    # Unwrap DataParallel before exporting portable checkpoint.
    if isinstance(encoder, torch.nn.DataParallel):
        scorer.encoder = encoder.module

    preds = [scorer.score(ex.query, model_ids) for ex in val_examples]
    report = evaluate_scorer_predictions(preds, [ex.scores for ex in val_examples], model_ids)
    print(
        f"Validation ({report.num_samples} queries): "
        f"Top-1-Hit={report.top1_hit * 100:.1f}% | "
        f"Top-3-Hit={report.top3_hit * 100:.1f}% | "
        f"Top-3-Agree={report.top3_agree * 100:.1f}% | "
        f"RMSE={report.rmse:.4f}"
    )

    saved = scorer.save_pretrained(args.output_dir)
    print(f"Exported portable checkpoint to: {saved}")


if __name__ == "__main__":
    main()
