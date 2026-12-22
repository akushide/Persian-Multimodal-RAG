import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from PIL import Image

class TextRetriever:
    def __init__(self, rows, model_name="intfloat/multilingual-e5-large"):
        self.rows = rows
        self.texts = [r.get("text", "") or "" for r in rows]
        self.bm25 = BM25Okapi([t.split() for t in self.texts])
        self.model = SentenceTransformer(model_name)
        passages = ["passage: " + t for t in self.texts]
        self.embeddings = self.model.encode(passages, normalize_embeddings=True, show_progress_bar=True)

    def search(self, query, k=10):
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        dense = np.dot(self.embeddings, q)
        sparse = np.asarray(self.bm25.get_scores(query.split()), dtype=float)
        # Normalize each score vector to [0,1] before a simple hybrid text score.
        def norm(x):
            d = x.max() - x.min()
            return (x - x.min()) / d if d > 0 else np.zeros_like(x)
        scores = 0.65 * norm(dense) + 0.35 * norm(sparse)
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]

class ClipPageRetriever:
    """Multilingual CLIP: Persian-capable text encoder aligned to CLIP ViT-B/32 image space."""
    def __init__(self, rows, image_model="clip-ViT-B-32",
                 text_model="sentence-transformers/clip-ViT-B-32-multilingual-v1"):
        self.rows = rows
        images = [Image.open(r["image_path"]).convert("RGB") for r in rows]
        self.image_features = SentenceTransformer(image_model).encode(
            images, batch_size=8, normalize_embeddings=True, show_progress_bar=True)
        self.text_encoder = SentenceTransformer(text_model)

    def search(self, query, k=10):
        feat = self.text_encoder.encode([query], normalize_embeddings=True)[0]
        scores = np.dot(self.image_features, feat)
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]

def rrf_fuse(*ranked_lists, k=60, top_k=10):
    scores = {}
    for ranked in ranked_lists:
        for rank, (idx, _score) in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
