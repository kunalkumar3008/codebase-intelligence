"""Helpers for retrieving evidence across multi-file questions."""


def contextual_queries(question, scope):
    """Return complementary searches for questions that span files."""
    question = str(question or "").strip()
    if not question or scope != "cross_file":
        return [question] if question else []

    return [
        question,
        (
            f"{question} source data training dataset JSON file read open "
            "load parse calibration prior"
        ),
        (
            f"{question} callers callees imports arguments parameters "
            "passed into calculation consumed by model returned output"
        ),
    ]


def merge_retrieval_batches(batches, max_results):
    """Merge ranked retrieval batches, rewarding evidence found by multiple facets."""
    merged = {}

    for batch_index, batch in enumerate(batches):
        for item in batch:
            key = (
                item.get("artifact_type", "function"),
                item.get("language", ""),
                item.get("file", ""),
                item.get("start_line", 0),
                item.get("end_line", 0),
                item.get("name", ""),
            )
            score = float(item.get("similarity", 0.0))
            entry = merged.get(key)

            if entry is None:
                entry = {
                    "item": dict(item),
                    "score": score,
                    "batches": set(),
                }
                merged[key] = entry
            elif score > entry["score"]:
                entry["item"] = dict(item)
                entry["score"] = score

            entry["batches"].add(batch_index)

    ranked = []
    for entry in merged.values():
        item = entry["item"]
        hit_count = len(entry["batches"])
        item["similarity"] = min(
            1.0,
            entry["score"] + 0.02 * (hit_count - 1),
        )
        if hit_count > 1:
            item["retrieval_type"] = "context_hybrid"
        ranked.append(item)

    ranked.sort(key=lambda item: item["similarity"], reverse=True)
    return ranked[:max(0, int(max_results))]
