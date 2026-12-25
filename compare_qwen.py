"""Run from the repo root: python compare_qwen.py <folder with the unzipped Qwen results>
Paired sign-flip tests and bootstrap intervals: Qwen3-VL visual vs text and vs CLIP visual."""
import sys, numpy as np, pandas as pd
Q, R = sys.argv[1], "results/m19_tests"
CLIP = {"pilot": "pilot_visual_metrics", "text": "text_visual_run_metrics", "table": "table_visual_run_metrics"}
rng = np.random.default_rng(42)
for s, f in CLIP.items():
    v = pd.read_csv(f"{Q}/{s}_visual.csv").set_index("qid")
    base = {"text": pd.read_csv(f"{Q}/{s}_text.csv").set_index("qid"),
            "clip": pd.read_csv(f"{R}/{f}.csv", encoding="utf-8-sig").set_index("qid")}
    n = len(v)
    for name, b in base.items():
        for c in ["recall_at_k", "mrr_at_k", "ndcg_at_k"]:
            d = (v[c] - b[c].loc[v.index]).values
            lo, hi = np.percentile(d[rng.integers(0, n, (20000, n))].mean(1), [2.5, 97.5])
            p = (np.sum(np.abs((rng.choice([-1, 1], (200000, n)) * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / 200001
            print(f"{s} qwen-{name} {c} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f}")
