"""Run from the repo root: python scripts/run_m19_tests.py
Frozen test CSVs are not modified; evaluation copies are written to out/."""
import json, subprocess, sys
from pathlib import Path
import pandas as pd

DOC = "M19_1404_V5"
SETS = {"text": "data/M19_external_test_final.csv",
        "table": "data/M19_table_test_final.csv"}
Path("out").mkdir(exist_ok=True)
rows = []
for name, src in SETS.items():
    q = pd.read_csv(src, dtype=str, encoding="utf-8-sig").fillna("")
    q["gold_evidence_ids"] = q.gold_evidence_ids.map(
        lambda s: ";".join(f"{DOC}:p{int(p):04d}" for p in s.split(";") if p.strip()))
    q["annotation_status"] = q.annotation_status.replace("approved", "reviewed")
    qpath = f"out/{name}_eval.csv"
    q.to_csv(qpath, index=False, encoding="utf-8-sig")
    for method in ("text", "visual", "hybrid"):
        run = f"out/{name}_{method}_run.jsonl"
        subprocess.run([sys.executable, "scripts/run_retrieval.py", "--questions", qpath,
                        "--method", method, "--output", run], check=True)
        subprocess.run([sys.executable, "scripts/evaluate_retrieval.py",
                        "--runs", run, "--questions", qpath], check=True)
        for line in open(run, encoding="utf-8"):
            r = json.loads(line)
            rows.append({"set": name, "qid": r["qid"], "method": method,
                         "ranked_pages": ";".join(str(x["page_number"]) for x in r["results"])})
pd.DataFrame(rows).to_csv("out/m19_ranked_pages.csv", index=False)
print(f"Done: out/m19_ranked_pages.csv ({len(rows)} rows)")
