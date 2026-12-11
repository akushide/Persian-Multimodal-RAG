"""Deterministic binary-relevance retrieval metrics.

Precision@K uses K as its denominator (unreturned positions count as non-relevant).
Duplicate evidence IDs are ignored after their first occurrence.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def _unique_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        value = str(item).strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def dcg(relevances: Sequence[int]) -> float:
    return sum(float(rel) / math.log2(rank + 2) for rank, rel in enumerate(relevances))


def retrieval_metrics(
    ranked_evidence_ids: Iterable[str],
    gold_evidence_ids: Iterable[str],
    k: int = 10,
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, reciprocal rank and binary nDCG@K."""
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    ranked = _unique_preserve_order(ranked_evidence_ids)[:k]
    gold = set(_unique_preserve_order(gold_evidence_ids))
    if not gold:
        raise ValueError("gold_evidence_ids must contain at least one evidence ID")

    hits = [1 if evidence_id in gold else 0 for evidence_id in ranked]
    hit_count = sum(hits)
    recall = hit_count / len(gold)
    precision = hit_count / k
    reciprocal_rank = next(
        (1.0 / (rank + 1) for rank, relevant in enumerate(hits) if relevant),
        0.0,
    )
    ideal = [1] * min(len(gold), k)
    ideal_dcg = dcg(ideal)
    ndcg = dcg(hits) / ideal_dcg if ideal_dcg else 0.0
    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr_at_k": reciprocal_rank,
        "ndcg_at_k": ndcg,
    }
