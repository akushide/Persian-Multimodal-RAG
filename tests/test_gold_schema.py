import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmrag.evaluation.gold import (
    is_scorable,
    parse_evidence_ids,
    validate_question_record,
    validate_gold_evidence_against_corpus,
)


class GoldSchemaTests(unittest.TestCase):
    def test_parse_semicolon_csv_value(self):
        self.assertEqual(parse_evidence_ids("doc:p1; doc:p2;doc:p1"), ["doc:p1", "doc:p2"])

    def test_parse_list_value(self):
        self.assertEqual(parse_evidence_ids(["doc:p1", "doc:p2"]), ["doc:p1", "doc:p2"])

    def test_reviewed_record_requires_gold(self):
        row = {
            "qid": "q1",
            "question": "پرسش آزمایشی",
            "gold_answer": "پاسخ مرجع",
            "gold_evidence_ids": "",
            "annotation_status": "reviewed",
        }
        self.assertTrue(any("require at least one" in error for error in validate_question_record(row)))

    def test_illustrative_record_is_not_scorable(self):
        row = {
            "qid": "example",
            "question": "نمونه",
            "gold_answer": "پاسخ نمونه",
            "gold_evidence_ids": "doc:p1",
            "annotation_status": "illustrative",
        }
        self.assertFalse(is_scorable(row))
        self.assertEqual(validate_question_record(row), [])

    def test_unknown_status_is_invalid(self):
        row = {
            "qid": "q1",
            "question": "پرسش",
            "gold_answer": "پاسخ",
            "gold_evidence_ids": "doc:p1",
            "annotation_status": "final",
        }
        self.assertTrue(any("annotation_status" in error for error in validate_question_record(row)))

    def test_gold_evidence_must_exist_in_corpus(self):
        records = [{
            "qid": "q1",
            "gold_evidence_ids": "doc:p1;doc:p_missing",
        }]
        errors = validate_gold_evidence_against_corpus(
            records, {"doc:p1", "doc:p2"}
        )
        self.assertEqual(
            errors,
            ["q1: Gold evidence ID not found in corpus: doc:p_missing"],
        )

    def test_gold_evidence_validation_accepts_existing_ids(self):
        records = [{"qid": "q1", "gold_evidence_ids": "doc:p1;doc:p2"}]
        self.assertEqual(
            validate_gold_evidence_against_corpus(records, {"doc:p1", "doc:p2"}),
            [],
        )


if __name__ == "__main__":
    unittest.main()
