"""Optional PyTorch/HuggingFace transformer bi-encoder scorer (e.g., mDeBERTaV3-base).

Designed for FP16/FP32 training on NVIDIA T4 GPUs (Kaggle Notebooks, no bfloat16)
and seamless weight loading on Apple Silicon macOS (MPS or CPU).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _require_ml_deps() -> tuple[Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "TransformerBiEncoderScorer requires optional ML dependencies. "
            "Install them with: pip install -e '.[ml]'"
        ) from exc
    return torch, transformers


def resolve_device(preferred: str = "auto") -> str:
    """Pick best available device (CUDA -> MPS -> CPU) without using bfloat16."""
    torch, _ = _require_ml_deps()
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TransformerBiEncoderScorer:
    """Pre-inference query scorer backed by a small transformer encoder + model embeddings.

    Computes:
        e(x) = L2Norm(Proj(MeanPool(Encoder(x))))
        s_j  = sigmoid(scale * (e(x)^T k_j) + b_j)
    """

    def __init__(
        self,
        model_ids: Sequence[str],
        *,
        backbone_name: str = "microsoft/mdeberta-v3-base",
        embedding_dim: int = 768,
        max_length: int = 256,
        device: str = "auto",
    ) -> None:
        torch, transformers = _require_ml_deps()
        self._torch = torch
        self.model_ids = list(model_ids)
        self.backbone_name = backbone_name
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.device = resolve_device(device)

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(backbone_name)
        self.encoder = transformers.AutoModel.from_pretrained(backbone_name)
        hidden_size = int(self.encoder.config.hidden_size)

        self.head = _BiEncoderHead(
            hidden_size=hidden_size,
            embedding_dim=embedding_dim,
            num_models=len(self.model_ids),
        )
        self.encoder.to(self.device)
        self.head.to(self.device)
        self.encoder.eval()
        self.head.eval()

    def encode_queries(self, queries: Sequence[str]) -> Any:
        batch = self.tokenizer(
            list(queries),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        outputs = self.encoder(**batch)
        token_emb = outputs.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.head.project_query(pooled)

    def score(self, query: str, model_ids: Sequence[str]) -> dict[str, float]:
        torch = self._torch
        self.encoder.eval()
        self.head.eval()
        with torch.no_grad():
            q_emb = self.encode_queries([query])
            probs = self.head.predict_probs(q_emb)[0].detach().cpu().tolist()

        prob_map = {mid: float(probs[i]) for i, mid in enumerate(self.model_ids)}
        mean_prob = sum(probs) / max(len(probs), 1)
        return {mid: prob_map.get(mid, mean_prob) for mid in model_ids}

    def save_pretrained(self, directory: str | Path) -> Path:
        torch = self._torch
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out_dir / "encoder")
        self.tokenizer.save_pretrained(out_dir / "encoder")
        # Save head in FP32 so it loads cleanly on CPU, MPS, or T4 CUDA.
        torch.save(
            {k: v.detach().cpu().float() for k, v in self.head.state_dict().items()},
            out_dir / "head.pt",
        )
        meta = {
            "backend": "transformer",
            "backbone_name": self.backbone_name,
            "model_ids": self.model_ids,
            "embedding_dim": self.embedding_dim,
            "max_length": self.max_length,
        }
        (out_dir / "scorer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load_pretrained(
        cls,
        directory: str | Path,
        *,
        device: str = "auto",
    ) -> TransformerBiEncoderScorer:
        torch, transformers = _require_ml_deps()
        in_dir = Path(directory)
        meta = json.loads((in_dir / "scorer_meta.json").read_text(encoding="utf-8"))
        inst = cls.__new__(cls)
        inst._torch = torch
        inst.model_ids = list(meta["model_ids"])
        inst.backbone_name = str(meta["backbone_name"])
        inst.embedding_dim = int(meta["embedding_dim"])
        inst.max_length = int(meta["max_length"])
        inst.device = resolve_device(device)

        inst.tokenizer = transformers.AutoTokenizer.from_pretrained(in_dir / "encoder")
        inst.encoder = transformers.AutoModel.from_pretrained(in_dir / "encoder")
        hidden_size = int(inst.encoder.config.hidden_size)
        inst.head = _BiEncoderHead(
            hidden_size=hidden_size,
            embedding_dim=inst.embedding_dim,
            num_models=len(inst.model_ids),
        )
        state = torch.load(in_dir / "head.pt", map_location="cpu", weights_only=True)
        inst.head.load_state_dict(state)
        inst.encoder.to(inst.device)
        inst.head.to(inst.device)
        inst.encoder.eval()
        inst.head.eval()
        return inst


class _BiEncoderHead:
    """Lazy torch.nn.Module factory to avoid importing torch at module import time."""

    def __new__(cls, hidden_size: int, embedding_dim: int, num_models: int) -> Any:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class _Head(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(hidden_size, embedding_dim)
                self.model_embeddings = nn.Parameter(
                    torch.randn(num_models, embedding_dim) * (embedding_dim**-0.5)
                )
                self.model_bias = nn.Parameter(torch.zeros(num_models))
                self.logit_scale = nn.Parameter(torch.tensor(4.0))

            def project_query(self, pooled: torch.Tensor) -> torch.Tensor:
                return F.normalize(self.proj(pooled), p=2, dim=-1)

            def similarity(self, q_emb: torch.Tensor) -> torch.Tensor:
                k_unit = F.normalize(self.model_embeddings, p=2, dim=-1)
                return q_emb @ k_unit.T

            def predict_logits(self, q_emb: torch.Tensor) -> torch.Tensor:
                return self.logit_scale * self.similarity(q_emb) + self.model_bias.unsqueeze(0)

            def predict_probs(self, q_emb: torch.Tensor) -> torch.Tensor:
                return torch.sigmoid(self.predict_logits(q_emb))

        return _Head()
