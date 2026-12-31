import re
from collections import defaultdict


STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "of", "to", "in", "on", "for", "and", "or",
    "with", "how", "what", "where", "which", "find",
    "show", "me", "this", "that", "does", "do",
    "function", "method", "code", "implement",
    "implementation", "please", "can", "you",
    "explain", "trace", "complete", "whole",
    "from", "into", "through", "used", "use",
    "using", "calculate", "calculated", "process",
    "processed", "data", "thing", "exact",
}


def artifact_key(item):
    return (
        item.get("artifact_type", "function"),
        item.get("language", ""),
        item.get("file", ""),
        item.get("start_line", 0),
        item.get("end_line", 0),
        item.get("name", ""),
    )


def normalize_name(name):
    name = str(name or "").strip()
    name = re.sub(r"\s+", "", name)
    name = re.sub(r"\(.*", "", name)
    return name.lower()


def split_identifier(value):
    value = str(value or "")
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", value)
    value = value.replace("_", " ")
    value = value.replace("::", " ")
    value = value.replace(".", " ")

    return {
        token.lower()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9]*", value)
        if len(token) > 1 and token.lower() not in STOP_WORDS
    }


def extract_identifiers(code):
    code = str(code or "")

    candidates = re.findall(
        r"\b[A-Za-z_][A-Za-z0-9_]*\b",
        code
    )

    identifiers = set()

    for candidate in candidates:
        if candidate.lower() in STOP_WORDS:
            continue

        if "_" in candidate or re.search(r"[a-z][A-Z]", candidate):
            identifiers.add(candidate.lower())

    return identifiers


def extract_query_symbols(question):
    candidates = re.findall(
        r"\b[A-Za-z_][A-Za-z0-9_]*\b",
        str(question or "")
    )

    symbols = set()

    for candidate in candidates:
        if candidate.lower() in STOP_WORDS:
            continue

        if "_" in candidate or re.search(r"[a-z][A-Z]", candidate):
            symbols.add(candidate.lower())

    return symbols


def get_calls(item):
    calls = item.get("calls", [])

    if not isinstance(calls, (list, tuple, set)):
        return set()

    return {
        normalize_name(call)
        for call in calls
        if call
    }


def get_item_name(item):
    return normalize_name(item.get("name", ""))


def get_item_text(item):
    return " ".join([
        str(item.get("name", "")),
        str(item.get("parameters", "")),
        str(item.get("file", "")),
        str(item.get("code", "")),
        " ".join(map(str, item.get("calls", []))),
        " ".join(map(str, item.get("imports", []))),
    ])


def query_term_score(question, item):
    query_terms = split_identifier(question)

    if not query_terms:
        return 0.0

    item_terms = split_identifier(get_item_text(item))

    if not item_terms:
        return 0.0

    overlap = query_terms.intersection(item_terms)

    return len(overlap) / len(query_terms)


def find_call_relationships(seed, artifacts):
    seed_name = get_item_name(seed)
    seed_calls = get_calls(seed)

    relationships = []

    for candidate in artifacts:
        if candidate is seed:
            continue

        candidate_name = get_item_name(candidate)
        candidate_calls = get_calls(candidate)

        if candidate_name and candidate_name in seed_calls:
            relationships.append(
                (candidate, "dataflow_callee", 0.95)
            )

        elif seed_name and seed_name in candidate_calls:
            relationships.append(
                (candidate, "dataflow_caller", 0.90)
            )

    return relationships


def find_symbol_relationships(seed, artifacts):
    seed_code = str(seed.get("code", ""))

    seed_symbols = extract_identifiers(seed_code)

    if not seed_symbols:
        return []

    relationships = []

    for candidate in artifacts:
        if candidate is seed:
            continue

        candidate_name = str(candidate.get("name", "")).lower()
        candidate_code = str(candidate.get("code", "")).lower()

        candidate_symbols = extract_identifiers(candidate_code)

        shared = seed_symbols.intersection(candidate_symbols)

        if candidate_name in seed_symbols:
            shared.add(candidate_name)

        if len(shared) >= 2:
            strength = min(0.85, 0.35 + 0.10 * len(shared))

            relationships.append(
                (candidate, "dataflow_shared_symbols", strength)
            )

    return relationships


def expand_dataflow_results(
    question,
    seed_results,
    artifacts,
    max_related=18,
):
    """
    Expand hybrid retrieval using source-level relationships.

    This is heuristic evidence discovery, not a formal proof of
    runtime data flow. Every relationship is labelled by its basis.
    """

    if not artifacts:
        return seed_results or []

    combined = {}

    for result in seed_results or []:
        copied = dict(result)
        copied.setdefault("retrieval_type", "hybrid")
        combined[artifact_key(copied)] = copied

    seeds = [
        result for result in (seed_results or [])
        if result.get("artifact_type", "function") in {
            "function", "source_section", "document",
            "document_section", "class", "file"
        }
    ]

    related_scores = defaultdict(float)
    related_types = {}

    # 1. Find exact symbols mentioned by the question.
    query_symbols = extract_query_symbols(question)

    for item in artifacts:
        name = get_item_name(item)
        code = str(item.get("code", "")).lower()

        for symbol in query_symbols:
            if name == symbol:
                key = artifact_key(item)
                related_scores[key] = max(
                    related_scores[key], 1.0
                )
                related_types[key] = "exact_symbol"

            elif re.search(
                rf"(?<![a-zA-Z0-9_]){re.escape(symbol)}"
                rf"(?![a-zA-Z0-9_])",
                code
            ):
                key = artifact_key(item)
                related_scores[key] = max(
                    related_scores[key], 0.80
                )
                related_types[key] = "symbol_reference"

    # 2. Follow direct callers and callees of the retrieved functions.
    for seed in seeds:
        if seed.get("artifact_type") != "function":
            continue

        for candidate, relation, strength in find_call_relationships(
            seed, artifacts
        ):
            key = artifact_key(candidate)

            if strength > related_scores[key]:
                related_scores[key] = strength
                related_types[key] = relation

    # 3. Find functions sharing important source identifiers.
    for seed in seeds:
        if seed.get("artifact_type") != "function":
            continue

        for candidate, relation, strength in find_symbol_relationships(
            seed, artifacts
        ):
            key = artifact_key(candidate)

            if strength > related_scores[key]:
                related_scores[key] = strength
                related_types[key] = relation

    # 4. Retrieve additional artifacts with direct query-term overlap.
    for item in artifacts:
        score = query_term_score(question, item)

        if score < 0.20:
            continue

        key = artifact_key(item)

        if score > related_scores[key]:
            related_scores[key] = score
            related_types[key] = "query_term_match"

    # 5. Merge without duplicating original seeds.
    artifact_lookup = {
        artifact_key(item): item
        for item in artifacts
    }

    additions = []

    for key, score in related_scores.items():
        if key in combined:
            continue

        item = artifact_lookup.get(key)

        if item is None:
            continue

        copied = dict(item)
        copied["similarity"] = float(score)
        copied["retrieval_type"] = related_types.get(
            key, "dataflow_related"
        )

        additions.append(copied)

    additions.sort(
        key=lambda item: item.get("similarity", 0.0),
        reverse=True
    )

    for item in additions[:max_related]:
        combined[artifact_key(item)] = item

    return list(combined.values())