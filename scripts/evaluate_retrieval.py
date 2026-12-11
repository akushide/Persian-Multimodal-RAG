import argparse, json
from pathlib import Path
import pandas as pd

def dcg(rels):
    return sum(rel / __import__("math").log2(i+2) for i, rel in enumerate(rels))

p = argparse.ArgumentParser()
p.add_argument("--runs", required=True)
p.add_argument("--questions", required=True)
p.add_argument("--k", type=int, default=10)
a = p.parse_args()

gold_df = pd.read_csv(a.questions).fillna("")
gold = {str(r.qid): set(x for x in str(r.gold_evidence_ids).split(";") if x)
        for r in gold_df.itertuples()}
runs = [json.loads(x) for x in open(a.runs, encoding="utf-8") if x.strip()]
metrics = []
for run in runs:
    target = gold.get(str(run["qid"]), set())
    ranked = [x["evidence_id"] for x in run["results"][:a.k]]
    hits = [1 if x in target else 0 for x in ranked]
    recall = len(set(ranked) & target) / len(target) if target else 0.0
    precision = sum(hits) / a.k
    rr = next((1/(i+1) for i, h in enumerate(hits) if h), 0.0)
    ideal = [1] * min(len(target), a.k)
    ndcg = dcg(hits) / dcg(ideal) if ideal else 0.0
    metrics.append((recall, precision, rr, ndcg))
if metrics:
    import numpy as np
    arr = np.array(metrics)
    print("Queries:", len(metrics))
    print("Recall@K, Precision@K, MRR@K, nDCG@K:", np.round(arr.mean(axis=0), 4))
else:
    print("No matching query runs.")
