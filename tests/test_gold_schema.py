import unittest

from mmrag.evaluation.gold import (
    is_scorable,
    parse_evidence_ids,
    validate_question_record,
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
            "gold_evidence_ids": "",
            "annotation_status": "reviewed",
        }
        self.assertTrue(any("require at least one" in error for error in validate_question_record(row)))

    def test_illustrative_record_is_not_scorable(self):
        row = {
            "qid": "example",
            "question": "نمونه",
            "gold_evidence_ids": "doc:p1",
            "annotation_status": "illustrative",
        }
        self.assertFalse(is_scorable(row))
        self.assertEqual(validate_question_record(row), [])

    def test_unknown_status_is_invalid(self):
        row = {
            "qid": "q1",
            "question": "پرسش",
            "gold_evidence_ids": "doc:p1",
            "annotation_status": "final",
        }
        self.assertTrue(any("annotation_status" in error for error in validate_question_record(row)))


if __name__ == "__main__":
    unittest.main()
