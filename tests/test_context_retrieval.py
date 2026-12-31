import unittest

from app.context_retrieval import contextual_queries, merge_retrieval_batches
from app.repo_map import classify_query_scope


class ContextRetrievalTests(unittest.TestCase):
    def test_cross_file_queries_search_data_sources_and_data_flow(self):
        question = "Where is the JSON training data used?"
        scope = classify_query_scope(question)
        queries = contextual_queries(
            question,
            scope,
        )

        self.assertEqual(scope, "cross_file")
        self.assertEqual(len(queries), 3)
        self.assertIn("JSON file read open load parse", queries[1])
        self.assertIn("callers callees imports", queries[2])

    def test_non_cross_file_query_is_not_expanded(self):
        self.assertEqual(
            contextual_queries("What is p_miss?", "symbol"),
            ["What is p_miss?"],
        )

    def test_merge_deduplicates_and_boosts_cross_facet_evidence(self):
        source = {
            "artifact_type": "function",
            "language": "python",
            "file": "backend/risk.py",
            "start_line": 10,
            "end_line": 20,
            "name": "load_prior",
            "similarity": 0.50,
        }
        unrelated = {
            "artifact_type": "function",
            "language": "python",
            "file": "backend/handler.py",
            "start_line": 30,
            "end_line": 40,
            "name": "compute_risk",
            "similarity": 0.51,
        }

        merged = merge_retrieval_batches(
            [[source, unrelated], [dict(source, similarity=0.48)]],
            max_results=10,
        )

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["name"], "load_prior")
        self.assertEqual(merged[0]["similarity"], 0.52)
        self.assertEqual(merged[0]["retrieval_type"], "context_hybrid")


if __name__ == "__main__":
    unittest.main()
