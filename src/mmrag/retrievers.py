import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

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
    def __init__(self, rows, model_name="openai/clip-vit-base-patch32"):
        self.rows = rows
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        images = [Image.open(r["image_path"]).convert("RGB") for r in rows]
        self.image_features = []
        batch_size = 8
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = images[start:start+batch_size]
                inputs = self.processor(images=batch, return_tensors="pt", padding=True).to(self.device)
                feats = self.model.get_image_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                self.image_features.append(feats.cpu())
        self.image_features = torch.cat(self.image_features, dim=0)

    def search(self, query, k=10):
        inputs = self.processor(text=[query], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            feat = self.model.get_text_features(**inputs)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            scores = (self.image_features.to(self.device) @ feat[0]).cpu().numpy()
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]

def rrf_fuse(*ranked_lists, k=60, top_k=10):
    scores = {}
    for ranked in ranked_lists:
        for rank, (idx, _score) in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
