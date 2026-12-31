from app.retrieval import CodeRetriever
from app.generation import generate_answer


def make_context(results):
    blocks = []
    for n, item in enumerate(results, 1):
        blocks.append(
            f"[E{n}]\n"
            f"Language: {item.get('language', 'text')}\n"
            f"Function: {item.get('name', 'unnamed')}\n"
            f"File: {item.get('file', 'unknown')}\n"
            f"Lines: {item.get('start_line', 0)}-{item.get('end_line', 0)}\n"
            f"Retrieval type: {item.get('retrieval_type', 'hybrid')}\n"
            f"Retrieval score: {float(item.get('similarity', 0.0)):.4f}\n"
            f"Imports: {item.get('imports', [])}\n"
            f"Calls: {item.get('calls', [])}\n"
            f"Artifact type: {item.get('artifact_type', 'function')}\n"
            f"Content complete: {item.get('content_complete', True)}\n"
            f"Complete source code:\n{item.get('code', '')}"
        )
    return "\n\n".join(blocks)


def main():
    print("Initializing Codebase Intelligence...")
    retriever = CodeRetriever()
    print("Ready. Type exit to quit.")
    while True:
        query = input("\nAsk a question: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue
        try:
            results, scope, map_summary = retriever.search_with_context(
                query, top_k=7, depth=1, min_score=0.15
            )
            if not results and not map_summary:
                print("Insufficient relevant source code retrieved.")
                continue
            answer = generate_answer(
                query,
                make_context(results),
                repo_map_summary=map_summary,
                query_scope=scope,
            )
            print(f"\n[scope: {scope}]\n" + answer)
            print("\nRetrieved source:")
            for item in results:
                print(
                    f"- {item['name']} | {item['file']} | "
                    f"{item.get('start_line')}-{item.get('end_line')} | "
                    f"{item.get('retrieval_type', 'hybrid')} | "
                    f"{float(item.get('similarity', 0.0)):.3f}"
                )
        except Exception as exc:
            print("Error:", exc)


if __name__ == "__main__":
    main()
