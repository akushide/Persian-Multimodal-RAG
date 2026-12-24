"""Weighted RRF of saved text and visual runs.

Tune (development questions only):  python scripts/tune_fusion.py --questions dev.csv
Apply a frozen weight (test set):   python scripts/tune_fusion.py --questions test.csv --weight 0.9
"""
import argparse, json, math
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--questions", required=True)
p.add_argument("--text", default="out/text_run.jsonl")
p.add_argument("--visual", default="out/visual_run.jsonl")
p.add_argument("--weight", type=float, help="fixed text weight between 0 and 1")
p.add_argument("--output", default="out/weighted_hybrid_run.jsonl")
a = p.parse_args()

def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["qid"]: r["results"] for r in map(json.loads, filter(str.strip, f))}

text, visual = load(a.text), load(a.visual)
q = pd.read_csv(a.questions, dtype=str).fillna("")
gold = {r.qid: set(filter(None, r.gold_evidence_ids.split(";"))) for r in q.itertuples()}
missing = [i for i in gold if i not in text or i not in visual]
if missing or not all(gold.values()):
    raise SystemExit(f"Missing runs or gold evidence. Missing runs: {missing}")

def fuse(qid, w, k=60):
    scores, info = {}, {}
    for weight, run in ((w, text), (1 - w, visual)):
        for rank, x in enumerate(run[qid][:10], 1):
            if weight > 0:
                e = x["evidence_id"]
                scores[e] = scores.get(e, 0) + weight / (k + rank)
                info[e] = x
    top = sorted(scores, key=scores.get, reverse=True)[:10]
    return [{**info[e], "score": scores[e]} for e in top]

def evaluate(w):
    total = [0, 0, 0]
    for qid, g in gold.items():
        hits = [i for i, x in enumerate(fuse(qid, w), 1) if x["evidence_id"] in g]
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(g), 10) + 1))
        total[0] += len(hits) / len(g)
        total[1] += 1 / hits[0] if hits else 0
        total[2] += sum(1 / math.log2(i + 1) for i in hits) / ideal
    return [round(t / len(gold), 4) for t in total]

if a.weight is None:
    table = pd.DataFrame([[w, *evaluate(w)] for w in [i / 20 for i in range(21)]],
                         columns=["text_weight", "recall", "mrr", "ndcg"])
    print(table.to_string(index=False))
    best = table.sort_values(["ndcg", "recall", "text_weight"], ascending=False).iloc[0]
    print(f"\nSelected on these questions: text_weight = {best.text_weight}")
else:
    if not 0 <= a.weight <= 1:
        p.error("--weight must be between 0 and 1")
    with open(a.output, "w", encoding="utf-8") as f:
        for qid in gold:
            row = {"qid": qid, "method": "weighted_hybrid", "results": fuse(qid, a.weight)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("recall, mrr, ndcg:", evaluate(a.weight), "\nWrote", a.output)
    