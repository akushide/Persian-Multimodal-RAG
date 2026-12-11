"""Evaluate retrieval runs against reviewed/adjudicated gold annotations."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmrag.evaluation.gold import is_scorable, parse_evidence_ids, validate_question_record
from mmrag.evaluation.retrieval_metrics import retrieval_metrics


def read_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output-csv", default=None)
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be a positive integer")

    questions = pd.read_csv(args.questions).fillna("")
    question_records = questions.to_dict(orient="records")
    qid_to_gold = {}
    for line_number, record in enumerate(question_records, start=2):
        errors = validate_question_record(record)
        if errors:
            raise ValueError(f"Question CSV line {line_number}: {'; '.join(errors)}")
        qid = str(record["qid"]).strip()
        if qid in qid_to_gold:
            raise ValueError(f"Duplicate qid in question file: {qid}")
        if is_scorable(record):
            qid_to_gold[qid] = parse_evidence_ids(record["gold_evidence_ids"])

    if not qid_to_gold:
        raise ValueError("No reviewed/adjudicated questions with gold evidence were found.")

    run_records = read_jsonl(args.runs)
    run_by_qid = {}
    for record in run_records:
        qid = str(record.get("qid", "")).strip()
        if not qid:
            raise ValueError("A run record has no qid.")
        if qid in run_by_qid:
            raise ValueError(f"Duplicate run for qid: {qid}")
        if qid not in qid_to_gold:
            raise ValueError(f"Run qid {qid!r} is absent from the scorable gold set.")
        run_by_qid[qid] = record

    missing = sorted(set(qid_to_gold) - set(run_by_qid))
    if missing:
        raise ValueError(f"Missing retrieval runs for {len(missing)} scorable qid(s): {missing[:10]}")

    question_meta = {str(r["qid"]).strip(): r for r in question_records}
    rows = []
    for qid, run in run_by_qid.items():
        ranked_ids = []
        for item in run.get("results", []):
            if "evidence_id" not in item:
                raise ValueError(f"Run {qid!r} contains a result without evidence_id.")
            ranked_ids.append(str(item["evidence_id"]))
        metrics = retrieval_metrics(ranked_ids, qid_to_gold[qid], args.k)
        meta = question_meta[qid]
        rows.append({
            "qid": qid,
            "method": run.get("method", ""),
            "domain": meta.get("domain", ""),
            "qtype": meta.get("qtype", ""),
            "difficulty": meta.get("difficulty", ""),
            **metrics,
        })

    result = pd.DataFrame(rows).sort_values("qid")
    output_path = args.output_csv or str(ROOT / "out" / f"{Path(args.runs).stem}_metrics.csv")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    metric_cols = ["recall_at_k", "precision_at_k", "mrr_at_k", "ndcg_at_k"]
    print(f"Scored questions: {len(result)}")
    print(f"K: {args.k}")
    print(result[metric_cols].mean().round(4).to_string())
    print(f"Per-question metrics saved to: {output_path}")
    print("Only reviewed/adjudicated gold records were scored; draft/illustrative records were excluded.")


if __name__ == "__main__":
    main()
