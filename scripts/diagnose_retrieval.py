"""Post hoc diagnostics for Discussion / Table 11. Run from the repo root."""
import collections, json
import pandas as pd

def pages(s): return [int(x) for x in str(s).split(";") if x.strip()]

def gold(f):
    q = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
    return {r.qid: {int(x.split(":p")[-1]) for x in r.gold_evidence_ids.split(";")} for r in q.itertuples()}

G = {"pilot": gold("data/questions/pilot_questions_gold_adjudicated.csv"),
     "text": gold("results/m19_tests/text_eval.csv"),
     "table": gold("results/m19_tests/table_eval.csv")}
R = {}
for r in pd.read_csv("results/m19_tests/m19_ranked_pages.csv").itertuples():
    R.setdefault((r.set, "CLIP", r.method), {})[r.qid] = pages(r.ranked_pages)
for m in ("text", "visual"):
    for line in open(f"results/{m}_run.jsonl", encoding="utf-8"):
        j = json.loads(line)
        R.setdefault(("pilot", "CLIP", m), {})[j["qid"]] = [x["page_number"] for x in j["results"]]
for s in G:
    for m in ("text", "visual"):
        d = pd.read_csv(f"results/m19_qwen/{s}_{m}.csv")
        R[(s, "Qwen", m)] = {r.qid: pages(r.ranked_pages) for r in d.itertuples()}

for s, g in G.items():
    for model in ("CLIP", "Qwen"):
        T, V = R[(s, model, "text")], R[(s, model, "visual")]
        c = collections.Counter(p for q in g for p in V[q])
        share = sum(n for _, n in c.most_common(10)) / sum(c.values())
        rec = lambda f: sum(len(set(f(q)) & g[q]) / len(g[q]) for q in g) / len(g)
        shared = [p in g[q] for q in g for p in set(T[q]) & set(V[q])]
        print(f"{s:5} {model:4} distinct={len(c):3} top10share={share:.3f} "
              f"visR={rec(lambda q: V[q]):.3f} textR={rec(lambda q: T[q]):.3f} "
              f"unionR={rec(lambda q: T[q] + V[q]):.3f} "
              f"shared/q={len(shared)/len(g):.2f} sharedRelevant={sum(shared)/len(shared):.3f} "
              f"p63={c[63]}/{len(g)} p64={c[64]}/{len(g)}")
