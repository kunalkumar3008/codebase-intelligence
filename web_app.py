import re
import shutil

import numpy as np
import streamlit as st

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.ingestion import ingest_github_repo_with_map
from app.embeddings import prepare_embedding_text, MODEL_NAME
from app.retrieval import QUERY_DICTIONARY
from app.context_retrieval import contextual_queries, merge_retrieval_batches
from app.call_graph import expand_results
from app.generation import generate_answer
from app.repo_map import (
    classify_query_scope,
    format_map_context,
    normalize_path as normalize_repo_path,
)


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Codebase Intelligence",
    page_icon="🧠",
    layout="wide"
)

MAX_RETRIEVAL_RESULTS = 15
MAX_GRAPH_RESULTS = 16

LANGUAGE_DISPLAY = {
    "cpp": "C++",
    "python": "Python",
    "java": "Java",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "tsx": "TSX",
    "go": "Go",
    "rust": "Rust",
    "markdown": "Markdown",
    "json": "JSON",
    "jsonc": "JSONC",
    "yaml": "YAML",
    "toml": "TOML",
    "text": "Text",
    "sql": "SQL",
    "csv": "CSV",
    "tsv": "TSV",
    "html": "HTML",
    "css": "CSS",
    "xml": "XML",
    "ini": "INI",
    "bash": "Shell",
    "dockerfile": "Dockerfile",
    "makefile": "Makefile",
    "rst": "reStructuredText",
    "graphql": "GraphQL"
}


# =====================================================
# MODEL
# =====================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


# =====================================================
# GENERAL HELPERS
# =====================================================

def get_language(item):
    return str(item.get("language", "unknown")).lower()


def get_artifact_type(item):
    return item.get("artifact_type", "function")


def get_display_language(language):
    return LANGUAGE_DISPLAY.get(language, language)


def normalize_symbol(name):
    return re.sub(r"\s+", "", str(name)).lower()


def short_name(name):
    name = normalize_symbol(name)
    name = name.split("::")[-1]
    name = name.split(".")[-1]
    return name


def chunk_id(item):
    return (
        get_artifact_type(item),
        get_language(item),
        item.get("file", ""),
        item.get("start_line", 0),
        item.get("end_line", 0),
        item.get("name", "")
    )


def function_signature(item):
    return (
        get_artifact_type(item),
        get_language(item),
        item.get("name", ""),
        item.get("file", ""),
        item.get("start_line", 0)
    )


def get_language_counts(items):
    counts = {}

    for item in items:
        language = get_language(item)
        counts[language] = counts.get(language, 0) + 1

    return counts


# =====================================================
# INDEX CREATION
# =====================================================

def create_index(artifacts):
    if not artifacts:
        raise ValueError("No repository artifacts available.")

    docs = [
        prepare_embedding_text(item)
        for item in artifacts
    ]

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(docs)

    model = load_embedding_model()

    embeddings = model.encode(
        docs,
        batch_size=16,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if len(embeddings) != len(artifacts):
        raise ValueError("Embedding count mismatch.")

    return vectorizer, matrix, embeddings, model


# =====================================================
# QUERY EXPANSION
# =====================================================

def expand_query(question):
    query_lower = question.lower()
    expanded_terms = []

    for concept, related_terms in QUERY_DICTIONARY.items():
        normalized = concept.replace("_", " ")

        if normalized in query_lower or concept in query_lower:
            expanded_terms.extend(related_terms)

    if expanded_terms:
        return question + " " + " ".join(expanded_terms)

    return question


STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "of", "to", "in", "on", "for", "and", "or",
    "with", "how", "what", "where", "which", "find",
    "show", "me", "this", "that", "does", "do",
    "function", "method", "code", "implement",
    "implementation", "please", "can", "you",
    "logic", "handle", "handles", "related",
    "explain", "calculate", "calculated",
    "defined", "definition", "used", "use",
    "work", "works", "give", "tell", "about",
    "does", "doing", "happens", "happen"
}


def tokenize_text(text):
    text = str(text or "")

    text = re.sub(
        r"([a-z])([A-Z])",
        r"\1 \2",
        text
    )

    text = text.replace("_", " ")

    return {
        token
        for token in re.findall(
            r"[a-zA-Z][a-zA-Z0-9]*",
            text.lower()
        )
        if len(token) > 1 and token not in STOP_WORDS
    }


def get_query_concepts(question):
    query_lower = question.lower().replace("-", " ")
    concepts = set()

    for concept in QUERY_DICTIONARY:
        normalized = concept.replace("_", " ").lower()

        if normalized in query_lower:
            concepts.add(concept.replace(" ", "_"))

    return concepts


def get_expanded_query_tokens(question):
    return tokenize_text(expand_query(question))


# =====================================================
# IDENTIFIER MATCHING
# =====================================================

def extract_query_identifiers(question):
    """
    Preserve original identifiers such as p_miss,
    calibrated_risk_kwargs, and calculateRisk.
    """

    candidates = re.findall(
        r"\b[A-Za-z_][A-Za-z0-9_]*\b",
        question
    )

    identifiers = set()

    for candidate in candidates:
        if candidate.lower() in STOP_WORDS:
            continue

        if "_" in candidate or re.search(r"[a-z][A-Z]", candidate):
            identifiers.add(candidate.lower())

    return identifiers


def calculate_identifier_score(question, item):
    identifiers = extract_query_identifiers(question)

    if not identifiers:
        return 0.0

    name = str(item.get("name", "")).lower()
    file_path = str(item.get("file", "")).lower()
    code = str(item.get("code", "")).lower()

    score = 0.0

    for identifier in identifiers:
        if identifier == name:
            score += 1.0
        elif identifier in name:
            score += 0.8
        elif re.search(
            rf"(?<![a-zA-Z0-9_]){re.escape(identifier)}"
            rf"(?![a-zA-Z0-9_])",
            code
        ):
            score += 0.65
        elif identifier in file_path:
            score += 0.45

    return min(score / max(len(identifiers), 1), 1.0)


# =====================================================
# PURPOSE AND TAG SCORING
# =====================================================

def calculate_purpose_score(query_tokens, item):
    keywords = item.get("purpose_keywords", [])

    if not keywords or not query_tokens:
        return 0.0

    purpose_tokens = tokenize_text(" ".join(map(str, keywords)))

    return len(query_tokens.intersection(purpose_tokens)) / len(query_tokens)


def calculate_tag_score(query_concepts, item):
    if not query_concepts:
        return 0.0

    item_tags = {
        str(tag).lower().replace(" ", "_")
        for tag in item.get("context_tags", [])
    }

    return len(query_concepts.intersection(item_tags)) / len(query_concepts)


# =====================================================
# ARTIFACT PRIOR
# =====================================================

def calculate_artifact_prior(item, question):
    kind = get_artifact_type(item)
    path = item.get("file", "").lower()
    name = item.get("name", "").lower()
    q = question.lower()

    score = 0.0

    if kind == "function":
        score += 0.06

    elif kind == "source_section":
        score += 0.025

    elif kind == "class":
        if "class" in q or "architecture" in q:
            score += 0.12

    elif kind in {"document", "document_section"}:
        if any(word in q for word in [
            "readme", "documentation", "config",
            "configuration", "install", "setup",
            "yaml", "json", "toml", "environment"
        ]):
            score += 0.15

    elif kind == "project_overview":
        if classify_query_scope(question) == "architecture":
            score += 0.45
        else:
            score += 0.04

    elif kind == "module_summary":
        scope = classify_query_scope(question)
        if scope == "architecture":
            score += 0.30
        elif scope == "cross_file":
            score += 0.16
        else:
            score += 0.02

    elif kind == "file_summary":
        scope = classify_query_scope(question)
        if scope in {"architecture", "cross_file"}:
            score += 0.14
        else:
            score += 0.03

    elif kind == "file":
        score += 0.01

    is_test = (
        name.startswith("test_")
        or "/tests/" in path
        or path.startswith("tests/")
        or "/test/" in path
    )

    if is_test and not any(word in q for word in [
        "test", "testing", "assert", "fixture"
    ]):
        score -= 0.12

    return score


# =====================================================
# HYBRID RETRIEVAL
# =====================================================

def retrieve(
    question,
    artifacts,
    vectorizer,
    matrix,
    embeddings,
    model,
    top_k=5,
    language=None
):
    if not question or not question.strip():
        return []

    expanded_question = expand_query(question)

    query_tokens = get_expanded_query_tokens(question)
    query_concepts = get_query_concepts(question)

    lexical = cosine_similarity(
        vectorizer.transform([expanded_question]),
        matrix
    )[0]

    query_embedding = model.encode(
        [expanded_question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0]

    semantic = embeddings @ query_embedding

    candidates = list(range(len(artifacts)))

    if language:
        candidates = [
            index for index in candidates
            if get_language(artifacts[index]) == language
        ]

    results = []

    for index in candidates:
        item = artifacts[index]

        semantic_score = float(semantic[index])
        lexical_score = float(lexical[index])

        purpose_score = calculate_purpose_score(
            query_tokens, item
        )

        tag_score = calculate_tag_score(
            query_concepts, item
        )

        identifier_score = calculate_identifier_score(
            question, item
        )

        prior = calculate_artifact_prior(item, question)

        final_score = (
            0.30 * semantic_score
            + 0.25 * lexical_score
            + 0.15 * purpose_score
            + 0.10 * tag_score
            + 0.20 * identifier_score
            + prior
        )

        if final_score < 0.04:
            continue

        result = dict(item)

        result["similarity"] = final_score
        result["semantic_score"] = semantic_score
        result["lexical_score"] = lexical_score
        result["purpose_score"] = purpose_score
        result["tag_score"] = tag_score
        result["identifier_score"] = identifier_score
        result["retrieval_type"] = "hybrid"

        results.append(result)

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:min(top_k, MAX_RETRIEVAL_RESULTS)]


# =====================================================
# EXACT FUNCTION MATCHING
# =====================================================

def named_matches(question, artifacts):
    """Find explicitly mentioned symbols, with or without parentheses.

    Queries such as "Where is p_miss calculated?" should resolve p_miss
    directly. The old implementation only recognized names followed by "(",
    which missed many natural-language symbol questions.
    """

    call_names = re.findall(
        r"(?<![\w:])"
        r"([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)"
        r"\s*\(",
        question,
    )

    identifier_names = re.findall(
        r"(?<![A-Za-z0-9_])"
        r"([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)"
        r"(?![A-Za-z0-9_])",
        question,
    )

    names = []

    for candidate in call_names + identifier_names:
        leaf = candidate.split("::")[-1]

        is_code_identifier = (
            "_" in leaf
            or bool(re.search(r"[a-z][A-Z]", leaf))
            or "::" in candidate
            or candidate in call_names
        )

        if is_code_identifier and candidate.lower() not in STOP_WORDS:
            if candidate not in names:
                names.append(candidate)

    matched = {}
    missing = []

    for name in names:
        target = normalize_symbol(name)
        ids = []

        for index, item in enumerate(artifacts):
            if get_artifact_type(item) != "function":
                continue

            full = normalize_symbol(item.get("name", ""))

            if "::" in target:
                is_match = full == target
            else:
                is_match = short_name(full) == target

            if is_match:
                ids.append(index)

        if ids:
            matched[name] = ids
        else:
            missing.append(name)

    return names, matched, missing


def is_source_request(question):
    q = question.lower()

    has_action = bool(re.search(
        r"\b(show|print|display|give|provide|extract|return)\b",
        q
    ))

    has_source_term = bool(re.search(
        r"\b(code|source|implementation|function|method)\b",
        q
    ))

    has_named_function = bool(re.search(
        r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s*\(",
        q
    ))

    return (
        has_action
        and "how" not in q
        and (has_source_term or has_named_function)
    )


def source_answer(ids, artifacts):
    blocks = []

    for index in ids:
        item = artifacts[index]

        blocks.append(
            f"**{item['name']} — {item['file']} "
            f"(lines {item['start_line']}-{item['end_line']})**\n\n"
            f"```{get_language(item)}\n"
            f"{item['code']}\n```"
        )

    return "\n\n".join(blocks)


# =====================================================
# DEDUPLICATION
# =====================================================

def dedupe_ids(ids, artifacts):
    result = []
    seen = set()

    for index in ids:
        signature = function_signature(artifacts[index])

        if signature not in seen:
            seen.add(signature)
            result.append(index)

    return result


# =====================================================
# CALL GRAPH
# =====================================================

def expand_retrieval_results(
    seed_results,
    artifacts,
    depth,
    language=None
):
    if not seed_results:
        return []

    seeds = [dict(item) for item in seed_results]

    function_seeds = [
        item for item in seeds
        if get_artifact_type(item) == "function"
    ]

    graph_functions = [
        item for item in artifacts
        if get_artifact_type(item) == "function"
    ]

    graph_results = []

    if depth > 0 and function_seeds:
        graph_results = expand_results(
            function_seeds,
            graph_functions,
            depth=depth
        )

    unique = {
        chunk_id(item): item
        for item in seeds
    }

    for item in graph_results:
        if language and get_language(item) != language:
            continue

        key = chunk_id(item)

        if key not in unique:
            copied = dict(item)
            copied["retrieval_type"] = "call_graph"
            unique[key] = copied

    return sorted(
        unique.values(),
        key=lambda item: (
            item.get("retrieval_type") == "call_graph",
            -float(item.get("similarity", 0.0))
        )
    )


# =====================================================
# DATA-FLOW / SYMBOL REFERENCE EXPANSION
# =====================================================

def extract_code_identifiers(text):
    """Extract exact code-like identifiers from source text."""
    text = str(text or "")

    return {
        token.lower()
        for token in re.findall(
            r"\b[A-Za-z_][A-Za-z0-9_]*\b",
            text
        )
        if "_" in token or re.search(r"[a-z][A-Z]", token)
    }


def expand_dataflow_results(
    question,
    seed_results,
    artifacts,
    max_related=18,
    language=None
):
    """
    Add source artifacts that define or reference identifiers explicitly
    mentioned in the question.

    This is evidence expansion, not a claim of formal static data-flow
    analysis. Exact identifier boundaries are used to avoid substring
    matches such as matching `risk` inside `enterprise_risk`.
    """

    if not seed_results:
        return []

    explicit_symbols = extract_query_identifiers(question)

    if not explicit_symbols:
        return list(seed_results)

    unique = {}
    original_order = []

    for item in seed_results:
        copied = dict(item)
        key = chunk_id(copied)

        if key not in unique:
            original_order.append(copied)

        unique[key] = copied

    candidates = []

    for index, original in enumerate(artifacts):
        item = dict(original)

        if language and get_language(item) != language:
            continue

        name = str(item.get("name", "")).lower()
        code = str(item.get("code", "")).lower()
        calls = item.get("calls", []) or []

        source_identifiers = extract_code_identifiers(code)
        source_identifiers.update(extract_code_identifiers(name))

        call_identifiers = set()

        for call in calls:
            call_identifiers.update(
                extract_code_identifiers(str(call))
            )

            # Also retain simple function names, which may not contain
            # underscores or camelCase.
            call_name = (
                str(call)
                .split("(")[0]
                .split("::")[-1]
                .split(".")[-1]
            )

            if call_name:
                call_identifiers.add(call_name.lower())

        matched_symbols = (
            explicit_symbols.intersection(source_identifiers)
            | explicit_symbols.intersection(call_identifiers)
        )

        # A declaration whose name exactly matches a queried symbol is
        # relevant even when its body does not repeat its own name.
        if name in explicit_symbols:
            matched_symbols.add(name)

        if not matched_symbols:
            continue

        key = chunk_id(item)

        if key in unique:
            # Keep the original retrieval score/type for existing evidence.
            continue

        item["similarity"] = min(
            0.95,
            0.55 + 0.15 * len(matched_symbols)
        )

        item["retrieval_type"] = "dataflow_reference"
        item["matched_symbols"] = sorted(matched_symbols)

        candidates.append(item)

    candidates.sort(
        key=lambda item: (
            -len(item.get("matched_symbols", [])),
            -float(item.get("similarity", 0.0)),
            item.get("file", ""),
            item.get("start_line", 0)
        )
    )

    chosen_candidates = candidates[:max_related]

    for item in chosen_candidates:
        unique[chunk_id(item)] = item

    # Keep direct retrieval evidence first, then explicit symbol references,
    # and finally call-graph-only additions. This makes the limited context
    # budget less likely to discard the cross-file references we just found.
    direct = [
        item for item in original_order
        if item.get("retrieval_type") != "call_graph"
    ]

    graph_only = [
        item for item in original_order
        if item.get("retrieval_type") == "call_graph"
    ]

    ordered = []
    seen = set()

    for item in direct + chosen_candidates + graph_only:
        key = chunk_id(item)

        if key not in seen:
            seen.add(key)
            ordered.append(unique.get(key, item))

    return ordered


# =====================================================
# BUILD SOURCE CONTEXT
# =====================================================

def make_context(selected):
    chunks = []
    max_context_chars = 18000
    total_chars = 0

    for number, result in enumerate(
        selected[:MAX_GRAPH_RESULTS],
        1
    ):
        item = result["artifact"]

        code = str(item.get("code", ""))

        chunk = (
            f"[E{number}]\n"
            f"Language: {get_language(item)}\n"
            f"Function: {item.get('name', 'unnamed')}\n"
            f"File: {item.get('file', 'unknown')}\n"
            f"Lines: {item.get('start_line', 0)}-"
            f"{item.get('end_line', 0)}\n"
            f"Retrieval type: {result.get('retrieval_type', 'unknown')}\n"
            f"Retrieval score: {result.get('score', 0.0):.4f}\n"
            f"Imports: {item.get('imports', [])}\n"
            f"Calls: {item.get('calls', [])}\n"
            f"Artifact type: {get_artifact_type(item)}\n"
            f"Content complete: {item.get('content_complete', True)}\n"
            f"Complete source code:\n{code}"
        )

        if total_chars + len(chunk) > max_context_chars:
            continue

        chunks.append(chunk)
        total_chars += len(chunk) + 2

    return "\n\n".join(chunks)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🧠 Codebase Intelligence")

repo_url = st.sidebar.text_input(
    "GitHub Repository URL",
    placeholder="https://github.com/username/repository"
)

top_k = st.sidebar.slider(
    "Results per search pass",
    1, 15, 5
)

use_graph = st.sidebar.toggle(
    "Enable Call Graph",
    True
)

use_llm_summaries = st.sidebar.toggle(
    "LLM Module Summaries (cached)",
    True,
    help="Generates semantic module & project summaries via Groq, cached per file hash in data/summary_cache.json."
)

depth = st.sidebar.slider(
    "Call Graph Depth",
    0, 3, 1
)

language_options = {
    "All languages": None,
    **{
        display: language
        for language, display in LANGUAGE_DISPLAY.items()
    }
}

language_choice = st.sidebar.selectbox(
    "Filter by language",
    list(language_options.keys())
)

selected_language = language_options[language_choice]


# =====================================================
# INDEX REPOSITORY
# =====================================================

if st.sidebar.button("Index Repository"):
    if not repo_url.strip():
        st.sidebar.error("Please enter a public GitHub repository URL.")

    else:
        new_temp_dir = None

        try:
            progress_bar = st.sidebar.progress(0.0, text="Cloning & indexing...")

            def _update_progress(done, total, label):
                frac = min(1.0, max(0.0, done / max(1, total)))
                progress_bar.progress(frac, text=label)

            with st.spinner("Cloning and indexing repository..."):
                artifacts, repo_map, new_temp_dir = ingest_github_repo_with_map(
                    repo_url.strip(),
                    use_llm_summaries=use_llm_summaries,
                    on_progress=_update_progress if use_llm_summaries else None,
                )
                progress_bar.empty()

                if not artifacts:
                    raise ValueError(
                        "No supported repository content found."
                    )

                vectorizer, matrix, embeddings, model = create_index(
                    artifacts
                )

                old_temp_dir = st.session_state.get("temp_dir")

                st.session_state.index = {
                    "artifacts": artifacts,
                    "repo_map": repo_map,
                    "vectorizer": vectorizer,
                    "matrix": matrix,
                    "embeddings": embeddings,
                    "model": model,
                    "repo_url": repo_url.strip()
                }

                st.session_state.temp_dir = str(new_temp_dir)
                st.session_state.messages = []

                if old_temp_dir:
                    shutil.rmtree(old_temp_dir, ignore_errors=True)

                st.sidebar.success(
                    f"Indexed {len(artifacts)} searchable artifacts!"
                )

        except Exception as exc:
            if new_temp_dir:
                shutil.rmtree(new_temp_dir, ignore_errors=True)

            st.sidebar.error(f"Indexing failed: {exc}")


# =====================================================
# EXAMPLE QUESTIONS
# =====================================================

st.sidebar.divider()

st.sidebar.markdown("""
**Example Questions**

- Explain the main execution flow.
- Find potential bugs in this repository.
- Identify performance bottlenecks.
- Are there any security issues?
- Explain the architecture.
- Show the complete function_name() function.
- Explain how memory is managed.
- Which functions handle database connections?
- Explain the configuration in config.json.
- What does the README say about installation?
- Where are the main classes defined?
- Explain the top-level initialization logic.
""")


# =====================================================
# MAIN INTERFACE
# =====================================================

st.title("🧠 Codebase Intelligence")

st.caption(
    "AI-powered multilingual codebase analysis "
    "using public GitHub repositories"
)

if "messages" not in st.session_state:
    st.session_state.messages = []


# =====================================================
# REPOSITORY INFORMATION
# =====================================================

if "index" in st.session_state:
    data = st.session_state.index
    artifacts = data["artifacts"]

    st.success(f"Indexed repository: {data['repo_url']}")

    function_records = [
        item for item in artifacts
        if get_artifact_type(item) == "function"
    ]

    language_counts = get_language_counts(artifacts)

    artifact_counts = {}

    for item in artifacts:
        kind = get_artifact_type(item)
        artifact_counts[kind] = artifact_counts.get(kind, 0) + 1

    st.markdown("### Languages detected")

    columns = st.columns(max(1, len(language_counts)))

    for column, (language, count) in zip(
        columns,
        language_counts.items()
    ):
        column.metric(get_display_language(language), count)

    st.caption(
        f"Functions: {len(function_records)} · "
        f"Searchable artifacts: {len(artifacts)}"
    )

    st.caption(
        "Artifact types: "
        + ", ".join(
            f"{kind}: {count}"
            for kind, count in artifact_counts.items()
        )
    )

    repo_map = data.get("repo_map")
    if repo_map:
        with st.expander("View Repository Map (Structure, Entry Points & Dependencies)"):
            stats = repo_map.get("summary_stats")
            if stats:
                st.caption(
                    f"Module summaries — Fresh LLM: {stats.get('generated', 0)} · "
                    f"Cached: {stats.get('cached', 0)} · "
                    f"Structural fallback: {stats.get('fallback', 0)} · "
                    f"Overview: {stats.get('overview_source', 'structural')}"
                )
            if repo_map.get("llm_project_summary"):
                st.markdown("**Architecture Summary (LLM):**")
                st.info(repo_map["llm_project_summary"])
            ep = repo_map.get("entry_points", [])
            if ep:
                st.markdown("**Entry points:** " + ", ".join(f"`{p}`" for p in ep[:10]))
            hubs = repo_map.get("hub_files", [])
            if hubs:
                st.markdown(
                    "**Core hub files:** "
                    + ", ".join(
                        f"`{h['file']}` (in={h['fan_in']}, out={h['fan_out']})"
                        for h in hubs[:8]
                    )
                )
            st.markdown("**Directory tree:**")
            st.code(repo_map.get("directory_tree", ""), language="text")
            mods = repo_map.get("module_summaries", {})
            if mods:
                st.markdown("**Module dependencies:**")
                for mod, info in list(mods.items())[:15]:
                    deps = ", ".join(info.get("depends_on_modules", [])) or "none"
                    source_tag = info.get("summary_source", "structural")
                    st.caption(
                        f"`{mod}` ({source_tag}) — {info['file_count']} files, "
                        f"{info['function_count']} funcs, depends on: {deps}"
                    )
                    if info.get("llm_summary"):
                        st.markdown(f"> {info['llm_summary']}")


# =====================================================
# CHAT HISTORY
# =====================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =====================================================
# PROCESS QUESTION
# =====================================================

question = st.chat_input("Ask anything about your codebase...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if "index" not in st.session_state:
            st.warning("Please index a GitHub repository first.")
            st.stop()

        data = st.session_state.index
        artifacts = data["artifacts"]

        selected = []
        answer = ""

        with st.status(
            "Analyzing repository...",
            expanded=True
        ) as status:

            repo_map = data.get("repo_map")
            query_scope = classify_query_scope(question)

            names, named, missing = named_matches(
                question,
                artifacts
            )

            exact_request = (
                is_source_request(question)
                and bool(names)
            )

            # -----------------------------------------
            # EXACT FUNCTION SOURCE LOOKUP
            # -----------------------------------------

            if exact_request:
                if missing:
                    answer = (
                        "Not found in the indexed repository: "
                        + ", ".join(missing)
                    )

                else:
                    ids = dedupe_ids(
                        [
                            index
                            for name in names
                            for index in named[name]
                        ],
                        artifacts
                    )

                    answer = source_answer(ids, artifacts)

                    selected = [
                        {
                            "artifact": artifacts[index],
                            "score": 1.0,
                            "retrieval_type": "exact_name"
                        }
                        for index in ids
                    ]

                status.update(
                    label="Exact source lookup complete",
                    state="complete",
                    expanded=False
                )

            # -----------------------------------------
            # NORMAL ANALYSIS
            # -----------------------------------------

            else:
                query_batches = [
                    retrieve(
                        search_query,
                        artifacts,
                        data["vectorizer"],
                        data["matrix"],
                        data["embeddings"],
                        data["model"],
                        top_k=top_k,
                        language=selected_language
                    )
                    for search_query in contextual_queries(
                        question,
                        query_scope,
                    )
                ]
                results = merge_retrieval_batches(
                    query_batches,
                    max_results=min(
                        MAX_RETRIEVAL_RESULTS,
                        top_k * len(query_batches),
                    ),
                )

                direct_ids = dedupe_ids(
                    [
                        index
                        for name in names
                        if name in named
                        for index in named[name]
                        if (
                            selected_language is None
                            or get_language(artifacts[index])
                            == selected_language
                        )
                    ],
                    artifacts
                )

                seed_map = {
                    chunk_id(result): dict(result)
                    for result in results
                }

                for index in direct_ids:
                    item = dict(artifacts[index])
                    item["similarity"] = 1.0
                    item["retrieval_type"] = "exact_name"
                    seed_map[chunk_id(item)] = item

                # Scope-aware hierarchical context injection
                if query_scope == "architecture":
                    for item in artifacts:
                        kind = get_artifact_type(item)
                        if kind in {"project_overview", "module_summary"}:
                            key = chunk_id(item)
                            if key not in seed_map:
                                copied = dict(item)
                                copied["similarity"] = 1.0 if kind == "project_overview" else 0.92
                                copied["retrieval_type"] = "repo_map"
                                seed_map[key] = copied

                    entry_files = set(
                        normalize_repo_path(p)
                        for p in (repo_map or {}).get("entry_points", [])[:4]
                    )
                    for item in artifacts:
                        if (
                            get_artifact_type(item) == "file_summary"
                            and normalize_repo_path(item.get("file", "")) in entry_files
                        ):
                            key = chunk_id(item)
                            if key not in seed_map:
                                copied = dict(item)
                                copied["similarity"] = 0.88
                                copied["retrieval_type"] = "repo_map_entry"
                                seed_map[key] = copied

                elif query_scope == "cross_file" and repo_map:
                    dep_graph = repo_map.get("dependency_graph", {})
                    neighbor_files = set()
                    for item in list(seed_map.values())[:5]:
                        fpath = normalize_repo_path(item.get("file", ""))
                        deps = dep_graph.get(fpath, {})
                        neighbor_files.update(deps.get("imports_internal", [])[:3])
                        neighbor_files.update(deps.get("imported_by", [])[:3])
                        neighbor_files.update(deps.get("calls_files", [])[:3])
                    for item in artifacts:
                        if (
                            get_artifact_type(item) == "file_summary"
                            and normalize_repo_path(item.get("file", "")) in neighbor_files
                        ):
                            key = chunk_id(item)
                            if key not in seed_map:
                                copied = dict(item)
                                copied["similarity"] = 0.78
                                copied["retrieval_type"] = "import_graph"
                                seed_map[key] = copied

                seed_results = list(seed_map.values())

                if not seed_results:
                    answer = (
                        "No relevant repository content was found. "
                        "Try a more specific question or filename."
                    )

                    status.update(
                        label="No relevant content found",
                        state="error",
                        expanded=False
                    )

                else:
                    if use_graph:
                        expanded = expand_retrieval_results(
                            seed_results,
                            artifacts,
                            depth=depth,
                            language=selected_language
                        )
                    else:
                        expanded = seed_results

                    # ---------------------------------
                    # DATA-FLOW / SYMBOL EXPANSION
                    # ---------------------------------

                    expanded = expand_dataflow_results(
                        question=question,
                        seed_results=expanded,
                        artifacts=artifacts,
                        max_related=18,
                        language=selected_language
                    )

                    # ---------------------------------
                    # MAP RESULTS BACK TO ARTIFACTS
                    # ---------------------------------

                    artifact_lookup = {
                        chunk_id(item): index
                        for index, item in enumerate(artifacts)
                    }

                    final_ids = []

                    for result in expanded:
                        index = artifact_lookup.get(
                            chunk_id(result)
                        )

                        if index is not None:
                            final_ids.append(index)

                    final_ids = dedupe_ids(
                        final_ids,
                        artifacts
                    )

                    selected = []

                    for index in final_ids[:MAX_GRAPH_RESULTS]:
                        item = artifacts[index]

                        matching_result = next(
                            (
                                result
                                for result in expanded
                                if chunk_id(result) == chunk_id(item)
                            ),
                            {}
                        )

                        selected.append({
                            "artifact": item,
                            "score": float(
                                matching_result.get(
                                    "similarity",
                                    0.0
                                )
                            ),
                            "retrieval_type": matching_result.get(
                                "retrieval_type",
                                "unknown"
                            )
                        })

                    # ---------------------------------
                    # BUILD CONTEXT
                    # ---------------------------------

                    context = make_context(selected)

                    if not context.strip():
                        answer = (
                            "Relevant repository content was found, "
                            "but no complete evidence blocks fit into "
                            "the analysis context."
                        )

                    else:
                        focus_files = [
                            s["artifact"].get("file", "")
                            for s in selected
                            if s["artifact"].get("file") and s["artifact"].get("file") != "PROJECT_OVERVIEW"
                        ]
                        map_summary = format_map_context(
                            repo_map,
                            scope=query_scope,
                            focus_files=focus_files,
                        )

                        answer = generate_answer(
                            question,
                            context,
                            repo_map_summary=map_summary,
                            query_scope=query_scope,
                        )

                    status.update(
                        label=f"Analysis complete (scope: {query_scope})",
                        state="complete",
                        expanded=False
                    )

        # ---------------------------------------------
        # DISPLAY ANSWER
        # ---------------------------------------------

        st.markdown(answer)

        # ---------------------------------------------
        # DISPLAY RETRIEVED SOURCE
        # ---------------------------------------------

        if selected:
            with st.expander("View Retrieved Repository Content"):
                for number, result in enumerate(selected, 1):
                    item = result["artifact"]
                    language = get_language(item)

                    st.markdown(
                        f"**[E{number}] {item.get('name', '')} — "
                        f"{item.get('file', '')} "
                        f"(Lines {item.get('start_line', '')}-"
                        f"{item.get('end_line', '')})**"
                    )

                    st.caption(
                        f"Type: {get_artifact_type(item)} "
                        f"| Language: {get_display_language(language)} "
                        f"| Retrieval: {result.get('retrieval_type', 'unknown')} "
                        f"| Score: {result['score']:.4f}"
                    )

                    st.code(
                        item.get("code", ""),
                        language=language
                    )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })