"""Evaluate retrieval runs against validated Gold evidence annotations."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmrag.evaluation.gold import (
    is_scorable,
    parse_evidence_ids,
    validate_question_record,
)
from mmrag.evaluation.retrieval_metrics import retrieval_metrics


def read_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path}, line {line_number}: {exc}"
                    ) from exc
    return records


def load_corpus_evidence_ids(corpus_path):
    """Load and validate unique evidence IDs from the evaluation corpus."""
    corpus_records = read_jsonl(corpus_path)
    if not corpus_records:
        raise ValueError(f"Corpus is empty: {corpus_path}")

    evidence_ids = set()
    for line_number, record in enumerate(corpus_records, start=1):
        evidence_id = str(record.get("evidence_id", "")).strip()
        if not evidence_id:
            raise ValueError(
                f"Corpus line {line_number} has no non-empty evidence_id."
            )
        if evidence_id in evidence_ids:
            raise ValueError(
                f"Duplicate evidence_id in corpus: {evidence_id!r}"
            )
        evidence_ids.add(evidence_id)

    return evidence_ids


def validate_gold_references(qid_to_gold, corpus_evidence_ids):
    """Fail fast when a scorable Gold annotation references absent evidence."""
    errors = []
    for qid, gold_ids in qid_to_gold.items():
        missing = sorted(set(gold_ids) - corpus_evidence_ids)
        if missing:
            errors.append(f"{qid}: {missing}")

    if errors:
        preview = "\n".join(f"  - {item}" for item in errors[:20])
        remaining = len(errors) - 20
        suffix = f"\n  ... and {remaining} more question(s)" if remaining > 0 else ""
        raise ValueError(
            "Gold evidence validation failed: one or more gold_evidence_ids "
            "do not exist in the supplied corpus. No metrics were calculated.\n"
            f"{preview}{suffix}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval runs against Gold evidence annotations."
    )
    parser.add_argument("--runs", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument(
        "--corpus",
        default=str(ROOT / "data" / "processed" / "pages.jsonl"),
        help="Corpus JSONL used for retrieval (default: data/processed/pages.jsonl).",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output-csv", default=None)
    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be a positive integer")

    corpus_evidence_ids = load_corpus_evidence_ids(args.corpus)

    questions = pd.read_csv(args.questions, dtype=str).fillna("")
    question_records = questions.to_dict(orient="records")
    qid_to_gold = {}
    seen_qids = set()

    for line_number, record in enumerate(question_records, start=2):
        errors = validate_question_record(record)
        if errors:
            raise ValueError(
                f"Question CSV line {line_number}: {'; '.join(errors)}"
            )

        qid = str(record["qid"]).strip()
        if qid in seen_qids:
            raise ValueError(f"Duplicate qid in question file: {qid}")
        seen_qids.add(qid)

        if is_scorable(record):
            qid_to_gold[qid] = parse_evidence_ids(record["gold_evidence_ids"])

    if not qid_to_gold:
        raise ValueError(
            "No reviewed/adjudicated/candidate Gold questions with evidence were found."
        )

    # Validate Gold references before loading or scoring retrieval runs.
    validate_gold_references(qid_to_gold, corpus_evidence_ids)

    run_records = read_jsonl(args.runs)
    run_by_qid = {}
    for record in run_records:
        qid = str(record.get("qid", "")).strip()
        if not qid:
            raise ValueError("A run record has no qid.")
        if qid in run_by_qid:
            raise ValueError(f"Duplicate run for qid: {qid}")
        if qid not in qid_to_gold:
            raise ValueError(
                f"Run qid {qid!r} is absent from the scorable gold set."
            )

        results = record.get("results", [])
        if not isinstance(results, list):
            raise ValueError(f"Run {qid!r}: results must be a list.")

        for item in results:
            if not isinstance(item, dict) or "evidence_id" not in item:
                raise ValueError(
                    f"Run {qid!r} contains a result without evidence_id."
                )
            retrieved_id = str(item["evidence_id"]).strip()
            if retrieved_id not in corpus_evidence_ids:
                raise ValueError(
                    f"Run {qid!r} contains evidence_id {retrieved_id!r} "
                    "that is absent from the supplied corpus."
                )

        run_by_qid[qid] = record

    missing = sorted(set(qid_to_gold) - set(run_by_qid))
    if missing:
        raise ValueError(
            f"Missing retrieval runs for {len(missing)} scorable qid(s): "
            f"{missing[:10]}"
        )

    question_meta = {
        str(record["qid"]).strip(): record for record in question_records
    }
    rows = []

    for qid, run in run_by_qid.items():
        ranked_ids = [
            str(item["evidence_id"]).strip()
            for item in run.get("results", [])
        ]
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
    output_path = args.output_csv or str(
        ROOT / "out" / f"{Path(args.runs).stem}_metrics.csv"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    metric_cols = [
        "recall_at_k",
        "precision_at_k",
        "mrr_at_k",
        "ndcg_at_k",
    ]
    print(f"Corpus evidence IDs validated: {len(corpus_evidence_ids)}")
    print(f"Scored questions: {len(result)}")
    print(f"K: {args.k}")
    print(result[metric_cols].mean().round(4).to_string())
    print(f"Per-question metrics saved to: {output_path}")
    print(
        "Scored records: reviewed, adjudicated, and candidate Gold. "
        "Candidate Gold results remain provisional pending independent "
        "expert sign-off."
    )


if __name__ == "__main__":
    main()
