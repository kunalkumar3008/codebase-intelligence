
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.call_graph import expand_results
from app.repo_map import (
    build_repository_map,
    classify_query_scope,
    format_map_context,
    load_repo_map,
)


MODEL_NAME = "all-MiniLM-L6-v2"


# =====================================================
# SOFTWARE ENGINEERING QUERY DICTIONARY
# =====================================================

QUERY_DICTIONARY = {
    "bug": [
        "error", "incorrect logic", "unexpected behavior",
        "edge case", "exception", "failure", "invalid condition",
    ],
    "performance": [
        "optimization", "slow execution", "time complexity",
        "inefficient algorithm", "bottleneck", "unnecessary computation",
    ],
    "memory": [
        "memory leak", "memory allocation", "deallocation",
        "heap", "stack", "buffer", "memory management",
    ],
    "security": [
        "vulnerability", "unsafe input", "input validation",
        "authentication", "authorization", "injection",
    ],
    "database": [
        "query", "transaction", "index", "connection",
        "database operation", "data persistence",
    ],
    "concurrency": [
        "thread", "parallel execution", "race condition",
        "deadlock", "mutex", "synchronization", "locking",
    ],
    "testing": [
        "unit test", "test case", "assertion",
        "validation", "boundary condition",
    ],
    "file handling": [
        "file read", "file write", "input output",
        "serialization", "deserialization",
    ],
    "architecture": [
        "system design", "module interaction", "dependencies",
        "class relationships", "program structure", "control flow",
    ],
    "code quality": [
        "readability", "maintainability", "duplicate code",
        "code complexity", "refactoring",
    ],
    "risk": [
        "probability", "likelihood", "impact", "severity",
        "risk assessment", "risk calculation", "risk score",
        "failure probability", "uncertainty", "threat",
        "potential loss", "exposure",
    ],
    "calculation": [
        "compute", "calculate", "estimate", "derive",
        "formula", "mathematical operation", "numeric result",
    ],
    "probability": [
        "likelihood", "chance", "probability distribution",
        "expected value", "statistical calculation",
        "monte carlo", "random sampling",
    ],
    "authentication": [
        "login", "identity verification", "credentials",
        "password validation", "token verification",
    ],
    "authorization": [
        "permission", "access control", "role checking",
        "privilege", "allowed operation",
    ],
    "networking": [
        "http request", "api call", "socket",
        "connection handling", "network communication",
    ],
    "backup": [
        "restore", "recovery", "backup creation",
        "data recovery", "failover",
    ],
}


STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "of", "to", "in", "on", "for", "and", "or",
    "with", "how", "what", "where", "which", "find",
    "show", "me", "this", "that", "does", "do",
    "function", "method", "code", "implement",
    "implementation", "please", "can", "you",
}


class CodeRetriever:

    def __init__(self):

        base_dir = Path(__file__).resolve().parent.parent

        embeddings_path = base_dir / "data" / "embeddings.npy"
        metadata_path = base_dir / "data" / "embedding_metadata.json"

        if not embeddings_path.exists():
            raise FileNotFoundError(
                "Embeddings not found. Run python -m app.embeddings first."
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                "Embedding metadata not found. Run python -m app.embeddings first."
            )

        self.embeddings = np.load(embeddings_path)

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if isinstance(self.metadata, dict):

            stored_model = self.metadata.get("model")

            if stored_model and stored_model != MODEL_NAME:
                raise ValueError(
                    f"Embedding model mismatch: {stored_model}"
                )

            self.metadata = self.metadata.get("functions", [])

        if len(self.embeddings) != len(self.metadata):
            raise ValueError(
                "Embeddings and metadata size do not match."
            )

        self.model = SentenceTransformer(MODEL_NAME)

        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
            keepdims=True
        )

        self.embeddings = (
            self.embeddings / np.maximum(norms, 1e-10)
        )

        print("CodeRetriever initialized successfully.")
        print("Total indexed functions:", len(self.metadata))

        languages = {
            item.get("language", "unknown")
            for item in self.metadata
        }

        print("Supported indexed languages:", sorted(languages))

        self.repo_map = load_repo_map() or build_repository_map(self.metadata)

    # =================================================
    # 1. NORMALIZE FUNCTION NAMES
    # =================================================

    @staticmethod
    def normalize_name(name):

        return str(name).split("::")[-1].strip().lower()

    # =================================================
    # 2. TOKENIZE TEXT
    # =================================================

    @staticmethod
    def tokenize(text):

        text = str(text or "")

        # Split camelCase and PascalCase.
        text = re.sub(
            r"([a-z])([A-Z])",
            r"\1 \2",
            text
        )

        tokens = re.findall(
            r"[a-zA-Z][a-zA-Z0-9_]*",
            text.lower()
        )

        return {
            token
            for token in tokens
            if token not in STOP_WORDS and len(token) > 1
        }

    # =================================================
    # 3. EXACT FUNCTION NAME SEARCH
    # =================================================

    def search_by_function_name(self, function_name):

        target = self.normalize_name(function_name)

        results = []

        for item in self.metadata:

            name = self.normalize_name(
                item.get("name", "")
            )

            if name == target:

                result = dict(item)

                result["similarity"] = 1.0
                result["retrieval_score"] = 1.0
                result["retrieval_type"] = "exact_name"

                results.append(result)

        return results

    # =================================================
    # 4. DETECT FUNCTION NAME IN QUERY
    # =================================================

    def detect_function_name(self, query):

        query_lower = query.lower()

        names = sorted(
            {
                item.get("name", "")
                for item in self.metadata
                if item.get("name")
            },
            key=len,
            reverse=True
        )

        for name in names:

            normalized = self.normalize_name(name)

            pattern = (
                r"(?<![a-zA-Z0-9_])"
                + re.escape(normalized)
                + r"\s*\("
            )

            if re.search(pattern, query_lower):
                return normalized

        return None

    # =================================================
    # 5. QUERY EXPANSION
    # =================================================

    @staticmethod
    def expand_query(query):

        query_lower = query.lower()

        expanded_terms = []

        for concept, related_terms in QUERY_DICTIONARY.items():

            if concept in query_lower:

                expanded_terms.extend(related_terms)

        if expanded_terms:
            return query + " " + " ".join(expanded_terms)

        return query

    # =================================================
    # 6. LANGUAGE FILTER
    # =================================================

    @staticmethod
    def filter_by_language(results, language=None):

        if not language:
            return results

        language = language.lower().strip()

        return [
            item for item in results
            if item.get("language", "").lower() == language
        ]

    # =================================================
    # 7. BUILD SEARCHABLE FUNCTION TEXT
    # =================================================

    @staticmethod
    def get_function_search_text(item):

        fields = [
            item.get("name", ""),
            item.get("parameters", ""),
            item.get("file", ""),
            item.get("language", ""),
            item.get("code", ""),
            " ".join(item.get("calls", [])),
            " ".join(item.get("imports", [])),
            " ".join(item.get("context_tags", [])),
            " ".join(item.get("purpose_keywords", [])),
        ]

        return " ".join(
            str(field) for field in fields if field
        )

    # =================================================
    # 8. KEYWORD MATCH SCORE
    # =================================================

    def keyword_match_score(self, query_tokens, item):

        if not query_tokens:
            return 0.0

        function_tokens = self.tokenize(
            self.get_function_search_text(item)
        )

        if not function_tokens:
            return 0.0

        matched = query_tokens.intersection(function_tokens)

        return len(matched) / len(query_tokens)

    # =================================================
    # 9. TAG MATCH SCORE
    # =================================================

    @staticmethod
    def tag_match_score(query, item):

        query_lower = query.lower()

        tags = item.get("context_tags", [])

        if not tags:
            return 0.0

        matches = [
            tag for tag in tags
            if tag.lower().replace("_", " ") in query_lower
            or tag.lower().replace("_", " ") in query_lower.replace("-", " ")
        ]

        return min(len(matches) / 2, 1.0)

    # =================================================
    # 10. PURPOSE KEYWORD MATCH SCORE
    # =================================================

    def purpose_match_score(self, query_tokens, item):

        purpose_keywords = set(
            self.tokenize(
                " ".join(item.get("purpose_keywords", []))
            )
        )

        if not query_tokens or not purpose_keywords:
            return 0.0

        matched = query_tokens.intersection(purpose_keywords)

        return len(matched) / len(query_tokens)

    # =================================================
    # 11. HYBRID SEARCH
    # =================================================

    def semantic_search(
        self,
        query,
        top_k=5,
        min_score=0.15,
        language=None
    ):

        expanded_query = self.expand_query(query)

        query_embedding = self.model.encode(
            expanded_query,
            normalize_embeddings=True
        )

        similarities = np.dot(
            self.embeddings,
            query_embedding
        )

        query_tokens = self.tokenize(expanded_query)

        candidates = []

        for index, item in enumerate(self.metadata):

            if language and item.get("language", "").lower() != language:
                continue

            semantic_score = float(similarities[index])

            keyword_score = self.keyword_match_score(
                query_tokens,
                item
            )

            purpose_score = self.purpose_match_score(
                query_tokens,
                item
            )

            tag_score = self.tag_match_score(
                expanded_query,
                item
            )

            # Weighted hybrid score.
            final_score = (
                0.45 * semantic_score
                + 0.25 * keyword_score
                + 0.20 * purpose_score
                + 0.10 * tag_score
            )

            if final_score < min_score:
                continue

            result = dict(item)

            result["similarity"] = semantic_score
            result["keyword_score"] = keyword_score
            result["purpose_score"] = purpose_score
            result["tag_score"] = tag_score
            result["retrieval_score"] = final_score
            result["retrieval_type"] = "hybrid"

            candidates.append(result)

        candidates.sort(
            key=lambda item: item["retrieval_score"],
            reverse=True
        )

        return candidates[:top_k]

    # =================================================
    # 12. MAIN SEARCH
    # =================================================

    def search(
        self,
        query,
        top_k=5,
        min_score=0.15,
        language=None
    ):

        if not query or not query.strip():
            return []

        if language:
            language = language.lower().strip()

        function_name = self.detect_function_name(query)

        if function_name:

            exact_results = self.search_by_function_name(
                function_name
            )

            exact_results = self.filter_by_language(
                exact_results,
                language
            )

            if exact_results:
                return exact_results[:top_k]

        return self.semantic_search(
            query,
            top_k=top_k,
            min_score=min_score,
            language=language
        )

    # =================================================
    # 13. SEARCH WITH CALL GRAPH
    # =================================================

    def search_with_graph(
        self,
        query,
        top_k=5,
        depth=1,
        min_score=0.15,
        language=None
    ):

        results = self.search(
            query,
            top_k=top_k,
            min_score=min_score,
            language=language
        )

        if not results:
            return []

        expanded_results = expand_results(
            results,
            self.metadata,
            depth=depth
        )

        return self.filter_by_language(
            expanded_results,
            language
        )

    # =================================================
    # 14. SCOPE-AWARE HIERARCHICAL SEARCH
    # =================================================

    def search_with_context(
        self,
        query,
        top_k=7,
        depth=1,
        min_score=0.15,
        language=None
    ):
        """Retrieve evidence + hierarchical repo map tailored to question scope."""
        scope = classify_query_scope(query)

        results = self.search_with_graph(
            query,
            top_k=top_k,
            depth=depth if scope != "architecture" else 1,
            min_score=min_score,
            language=language,
        )

        if scope == "architecture":
            summary_items = [
                dict(item, similarity=1.0, retrieval_type="repo_map")
                for item in self.metadata
                if item.get("artifact_type") in {"project_overview", "module_summary"}
            ]
            seen = {
                (i.get("artifact_type"), i.get("file"), i.get("start_line"), i.get("name"))
                for i in summary_items
            }
            merged = list(summary_items)
            for item in results:
                key = (item.get("artifact_type"), item.get("file"), item.get("start_line"), item.get("name"))
                if key not in seen:
                    merged.append(item)
                    seen.add(key)
            results = merged[: max(top_k, 10)]

        focus_files = [
            item.get("file", "")
            for item in results
            if item.get("file") and item.get("file") != "PROJECT_OVERVIEW"
        ]
        map_summary = format_map_context(
            self.repo_map,
            scope=scope,
            focus_files=focus_files,
        )

        return results, scope, map_summary
