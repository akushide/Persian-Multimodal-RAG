import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmrag.evaluation.retrieval_metrics import retrieval_metrics


class RetrievalMetricsTests(unittest.TestCase):
    def test_perfect_ranking(self):
        result = retrieval_metrics(["a", "b", "c"], ["a", "b"], k=3)
        self.assertAlmostEqual(result["recall_at_k"], 1.0)
        self.assertAlmostEqual(result["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(result["mrr_at_k"], 1.0)
        self.assertAlmostEqual(result["ndcg_at_k"], 1.0)

    def test_relevant_item_at_second_position(self):
        result = retrieval_metrics(["x", "a"], ["a"], k=2)
        self.assertAlmostEqual(result["recall_at_k"], 1.0)
        self.assertAlmostEqual(result["precision_at_k"], 0.5)
        self.assertAlmostEqual(result["mrr_at_k"], 0.5)

    def test_no_hits(self):
        result = retrieval_metrics(["x", "y"], ["a"], k=2)
        self.assertEqual(result["recall_at_k"], 0.0)
        self.assertEqual(result["precision_at_k"], 0.0)
        self.assertEqual(result["mrr_at_k"], 0.0)
        self.assertEqual(result["ndcg_at_k"], 0.0)

    def test_duplicate_results_are_counted_once(self):
        result = retrieval_metrics(["a", "a", "b"], ["a", "b"], k=3)
        self.assertAlmostEqual(result["recall_at_k"], 1.0)
        self.assertAlmostEqual(result["precision_at_k"], 2 / 3)

    def test_short_result_list_keeps_k_denominator(self):
        result = retrieval_metrics(["a"], ["a"], k=5)
        self.assertAlmostEqual(result["precision_at_k"], 0.2)

    def test_invalid_k_and_empty_gold(self):
        with self.assertRaises(ValueError):
            retrieval_metrics(["a"], ["a"], k=0)
        with self.assertRaises(ValueError):
            retrieval_metrics(["a"], [], k=5)


if __name__ == "__main__":
    unittest.main()
