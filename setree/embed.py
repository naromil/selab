"""all-MiniLM-L6-v2 sentence embeddings (assets from scripts/fetch_data.sh).

Recipe: WordPiece (lowercase) -> ONNX -> attention-masked mean pool -> L2 norm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import BertWordPieceTokenizer

from .paths import DATA

MAX_LENGTH = 256  # sentence-transformers runtime default
DEFAULT_ASSET_DIR = DATA / "all-minilm-l6-v2"


class Embedder:
    dim = 384

    def __init__(self, asset_dir: str | Path | None = None):
        d = Path(asset_dir or DEFAULT_ASSET_DIR)
        self.tokenizer = BertWordPieceTokenizer(str(d / "vocab.txt"), lowercase=True)
        self.tokenizer.enable_truncation(MAX_LENGTH)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Returns an (n, 384) float32 array of unit vectors."""
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i : i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = self.session.run(
                None,
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
            )[0]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
            out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, self.dim), np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
