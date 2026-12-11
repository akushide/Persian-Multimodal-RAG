"""Validate question/gold CSV before benchmark execution."""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmrag.evaluation.gold import validate_question_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True, help="Question/gold CSV path")
    args = parser.parse_args()

    frame = pd.read_csv(args.questions).fillna("")
    errors = []
    seen_qids = set()
    for index, row in enumerate(frame.to_dict(orient="records"), start=2):
        qid = str(row.get("qid", "")).strip()
        if qid in seen_qids:
            errors.append(f"line {index}: duplicate qid {qid!r}")
        seen_qids.add(qid)
        for error in validate_question_record(row):
            errors.append(f"line {index} ({qid or 'no qid'}): {error}")

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print("-", error)
        raise SystemExit(1)

    statuses = frame["annotation_status"].astype(str).str.strip().str.lower()
    scorable = int(statuses.isin(["reviewed", "adjudicated"]).sum())
    excluded = len(frame) - scorable
    print(f"VALIDATION PASSED: {len(frame)} records; {scorable} scorable; {excluded} excluded from scoring.")


if __name__ == "__main__":
    main()
