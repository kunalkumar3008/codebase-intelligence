
from collections import defaultdict, deque
from pathlib import PurePosixPath
import re


# =====================================================
# 1. NORMALIZATION
# =====================================================

def normalize_name(name):
    """Normalize qualified and method names."""

    name = str(name).strip()

    # Remove function arguments if present.
    name = re.sub(r"\s*\(.*$", "", name)

    # Handle C++ and Rust-style qualification.
    name = name.split("::")[-1]

    # Handle JavaScript, Python and Java-style member access.
    name = name.split(".")[-1]

    return name.strip()


def normalize_path(path):
    return str(PurePosixPath(str(path))).replace("\\", "/")


# =====================================================
# 2. FUNCTION IDENTIFICATION
# =====================================================

def function_id(func):
    """
    Unique identity for an extracted function.

    Includes language, file, line and function name.
    """

    return (
        func.get("language", "unknown"),
        normalize_path(func.get("file", "")),
        func.get("start_line", 0),
        func.get("name", "")
    )


# =====================================================
# 3. BUILD FUNCTION INDEX
# =====================================================

def build_function_index(functions):

    name_index = defaultdict(list)
    file_index = defaultdict(list)

    for func in functions:

        name = normalize_name(func.get("name", ""))

        if not name:
            continue

        name_index[name].append(func)

        file_index[
            normalize_path(func.get("file", ""))
        ].append(func)

    return name_index, file_index


# =====================================================
# 4. RESOLVE FUNCTION CALL
# =====================================================

def resolve_call(
    call,
    caller,
    name_index,
    file_index
):
    """
    Resolve a function call using available metadata.

    Priority:
    1. Exact qualified name.
    2. Same-file function.
    3. Same-language function.
    4. Unique global match.

    Ambiguous matches are ignored rather than
    connecting unrelated functions.
    """

    if isinstance(call, dict):
        call = call.get("name", "")

    call = str(call).strip()

    if not call:
        return []

    called_name = normalize_name(call)

    if not called_name:
        return []

    possible = name_index.get(called_name, [])

    if not possible:
        return []

    caller_id = function_id(caller)

    possible = [
        func for func in possible
        if function_id(func) != caller_id
    ]

    if not possible:
        return []

    # Prefer functions from the same file.
    caller_file = normalize_path(
        caller.get("file", "")
    )

    same_file = [
        func for func in possible
        if normalize_path(func.get("file", "")) == caller_file
    ]

    if len(same_file) == 1:
        return same_file

    if len(same_file) > 1:
        return []

    # Prefer same-language functions.
    caller_language = caller.get("language", "unknown")

    same_language = [
        func for func in possible
        if func.get("language", "unknown") == caller_language
    ]

    if len(same_language) == 1:
        return same_language

    if len(same_language) > 1:
        return []

    # A unique global match is safe to connect.
    if len(possible) == 1:
        return possible

    # Do not guess when multiple targets are possible.
    return []


# =====================================================
# 5. BUILD CALL GRAPH
# =====================================================

def build_call_graph(functions):
    """
    Build caller -> callee relationships.

    Uses language and file metadata to reduce
    incorrect connections.
    """

    graph = defaultdict(set)

    name_index, file_index = build_function_index(
        functions
    )

    for func in functions:

        caller_id = function_id(func)

        graph[caller_id]

        for call in func.get("calls", []):

            callees = resolve_call(
                call,
                func,
                name_index,
                file_index
            )

            for callee in callees:

                callee_id = function_id(callee)

                if callee_id != caller_id:
                    graph[caller_id].add(callee_id)

    return graph


# =====================================================
# 6. EXPAND RETRIEVED RESULTS
# =====================================================

def expand_results(results, functions, depth=1):
    """
    Expand search results using both callers and callees.

    Original semantic results remain first.
    Related functions are appended afterward.
    """

    if not results:
        return []

    depth = max(0, int(depth))

    graph = build_call_graph(functions)

    # Reverse graph: callee -> callers.
    reverse_graph = defaultdict(set)

    for caller, callees in graph.items():

        for callee in callees:
            reverse_graph[callee].add(caller)

    selected_ids = {
        function_id(result)
        for result in results
    }

    visited = set(selected_ids)

    queue = deque(
        (item_id, 0)
        for item_id in selected_ids
    )

    # Breadth-first traversal.
    while queue:

        current, level = queue.popleft()

        if level >= depth:
            continue

        neighbours = (
            graph.get(current, set())
            | reverse_graph.get(current, set())
        )

        for neighbour in neighbours:

            if neighbour not in visited:

                visited.add(neighbour)

                queue.append(
                    (neighbour, level + 1)
                )

    # Preserve original results and their scores.
    expanded = [
        dict(result)
        for result in results
    ]

    for func in functions:

        item_id = function_id(func)

        if (
            item_id in visited
            and item_id not in selected_ids
        ):

            related = dict(func)

            related["similarity"] = 0.0
            related["retrieval_type"] = "call_graph"

            expanded.append(related)

            selected_ids.add(item_id)

    return expanded
