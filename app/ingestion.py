import json
import re
import shutil
import subprocess
import tempfile

from pathlib import Path
from urllib.parse import urlparse

from app.parser import (
    LANGUAGE_EXTENSIONS,
    parse_source,
    detect_language,
    extract_functions,
    extract_calls,
    extract_imports,
)
from app.repo_map import (
    build_repository_map,
    build_summary_artifacts,
    save_repo_map,
)

OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "code_chunks.json"
)

# =====================================================
# SOFTWARE ENGINEERING CONCEPT DICTIONARY
# =====================================================

CONCEPT_DICTIONARY = {
    "risk": [
        "risk", "probability", "severity", "impact",
        "threat", "exposure", "vulnerability", "likelihood",
    ],
    "authentication": [
        "auth", "authenticate", "login", "password",
        "credential", "token", "session",
    ],
    "authorization": [
        "permission", "access control", "role", "privilege",
        "authorize",
    ],
    "database": [
        "database", "sql", "query", "transaction",
        "commit", "rollback", "cursor", "record",
    ],
    "security": [
        "security", "encrypt", "decrypt", "hash",
        "sanitize", "validate", "injection",
    ],
    "performance": [
        "performance", "optimize", "benchmark", "cache",
        "latency", "throughput", "bottleneck",
    ],
    "memory": [
        "memory", "allocate", "deallocate", "free",
        "pointer", "buffer", "heap", "stack",
    ],
    "concurrency": [
        "thread", "mutex", "lock", "synchronization",
        "parallel", "async", "await", "goroutine",
    ],
    "file_handling": [
        "file", "read", "write", "open", "close",
        "serialize", "deserialize", "path",
    ],
    "error_handling": [
        "error", "exception", "failure", "try",
        "catch", "raise", "panic", "recover",
    ],
    "testing": [
        "test", "assert", "mock", "fixture",
        "validate", "verification",
    ],
    "networking": [
        "http", "request", "response", "socket",
        "network", "api", "endpoint", "connection",
    ],
    "calculation": [
        "calculate", "compute", "evaluate", "estimate",
        "score", "sum", "average", "probability",
    ],
    "data_processing": [
        "process", "transform", "parse", "convert",
        "filter", "aggregate", "normalize",
    ],
    "logging": [
        "log", "logger", "debug", "trace",
        "monitor", "telemetry",
    ],
    "backup_recovery": [
        "backup", "restore", "recover", "recovery",
        "snapshot", "replica",
    ],
}


def generate_context_tags(function):
    """Generate retrieval hints from source metadata."""

    name = function.get("name", "")
    parameters = function.get("parameters", "")
    file_path = function.get("file", "")
    language = function.get("language", "")
    calls = function.get("calls", [])
    imports = function.get("imports", [])
    code = function.get("code", "")

    searchable_text = " ".join([
        name,
        parameters,
        file_path,
        language,
        " ".join(calls),
        " ".join(imports),
        code,
    ]).lower()

    searchable_text = re.sub(
        r"([a-z])([A-Z])",
        r"\1 \2",
        searchable_text,
    ).replace("_", " ")

    tags = set()

    for concept, keywords in CONCEPT_DICTIONARY.items():
        if any(keyword.lower() in searchable_text for keyword in keywords):
            tags.add(concept)

    name_lower = name.lower()

    patterns = {
        "data_retrieval": ("get", "fetch", "retrieve"),
        "data_modification": ("set", "update", "modify"),
        "data_deletion": ("delete", "remove", "erase"),
        "initialization": ("create", "build", "initialize"),
        "calculation": ("calculate", "compute", "estimate"),
        "validation": ("validate", "check", "verify"),
        "search": ("find", "search", "lookup"),
        "communication": ("send", "publish", "dispatch"),
    }

    for tag, prefixes in patterns.items():
        if name_lower.startswith(prefixes):
            tags.add(tag)

    return sorted(tags)


def generate_purpose_keywords(function):
    combined = " ".join([
        function.get("name", ""),
        function.get("parameters", ""),
        function.get("file", ""),
        " ".join(function.get("calls", [])),
        " ".join(function.get("imports", [])),
    ])

    combined = re.sub(
        r"([a-z])([A-Z])",
        r"\1 \2",
        combined,
    ).replace("_", " ")

    words = re.findall(
        r"[a-zA-Z][a-zA-Z0-9]*",
        combined,
    )

    stop_words = {
        "self", "this", "return", "void",
        "int", "string", "str", "bool",
        "public", "private", "static",
        "class", "def", "function",
    }

    return sorted({
        word.lower()
        for word in words
        if len(word) > 2 and word.lower() not in stop_words
    })[:40]


def enrich_function(function):
    enriched = dict(function)
    enriched["context_tags"] = generate_context_tags(function)
    enriched["purpose_keywords"] = generate_purpose_keywords(function)
    return enriched


# =====================================================
# 1. CLONE PUBLIC GITHUB REPOSITORY
# =====================================================

def clone_github_repo(repo_url):
    parsed = urlparse(repo_url.strip())

    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
        or not parsed.path.strip("/")
        or parsed.query
    ):
        raise ValueError(
            "Enter a valid public GitHub HTTPS repository URL."
        )

    parts = parsed.path.strip("/").split("/")

    if len(parts) != 2:
        raise ValueError(
            "Enter a repository URL like "
            "https://github.com/owner/repository"
        )

    owner, repo = parts
    repo = repo.removesuffix(".git")

    if not owner or not repo:
        raise ValueError("Invalid GitHub repository URL.")

    temp_dir = Path(tempfile.mkdtemp(prefix="codebase_"))
    repo_path = temp_dir / repo

    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                f"https://github.com/{owner}/{repo}.git",
                str(repo_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )

    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError(
            "Repository cloning timed out. Try a smaller repository."
        ) from exc

    except subprocess.CalledProcessError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        error = exc.stderr.strip() if exc.stderr else str(exc)
        raise ValueError(
            f"Could not clone repository: {error}"
        ) from exc

    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return repo_path, temp_dir


# =====================================================
# 2. FILE COLLECTION AND ARTIFACT CONFIGURATION
# =====================================================

IGNORED_DIRS = {
    ".git", "build", "dist", "target", "out", "bin", "obj",
    "cmake-build-debug", "cmake-build-release", "third_party",
    "node_modules", "vendor", "venv", ".venv", "__pycache__",
    ".idea", ".next", ".gradle",
}

MAX_FILE_SIZE = 1_000_000
SECTION_LINES = 60
SECTION_OVERLAP = 8
MAX_SECTION_CHARS = 6000

TEXT_EXTENSIONS = {
    ".md": "markdown",
    ".mdx": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".json": "json",
    ".jsonc": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".conf": "text",
    ".xml": "xml",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".csv": "csv",
    ".tsv": "tsv",
    ".graphql": "graphql",
    ".gql": "graphql",
    ".sh": "bash",
    ".bash": "bash",
}

TEXT_FILENAMES = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "requirements.txt": "text",
    ".gitignore": "text",
    ".dockerignore": "text",
    ".env.example": "text",
}

EXCLUDED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "cargo.lock",
    "poetry.lock",
    "uv.lock",
    ".env",
}


def detect_index_language(file):
    if file.name.lower() in EXCLUDED_FILENAMES:
        return None

    return (
        detect_language(file)
        or TEXT_FILENAMES.get(file.name.lower())
        or TEXT_EXTENSIONS.get(file.suffix.lower())
    )


def collect_repository_files(repo_path):
    files = []

    for file in repo_path.rglob("*"):
        if not file.is_file() or file.is_symlink():
            continue

        relative_parts = file.relative_to(repo_path).parts

        if any(part in IGNORED_DIRS for part in relative_parts):
            continue

        if not detect_index_language(file):
            continue

        try:
            if file.stat().st_size <= MAX_FILE_SIZE:
                files.append(file)
        except OSError:
            continue

    return sorted(files)


# =====================================================
# 3. ARTIFACT HELPERS
# =====================================================

def split_sections(lines, first_line=1):
    """Split content into bounded, overlapping sections."""

    i = 0

    while i < len(lines):
        j = i
        size = 0

        while j < len(lines) and j - i < SECTION_LINES:
            line_size = len(lines[j]) + 1

            if j > i and size + line_size > MAX_SECTION_CHARS:
                break

            size += line_size
            j += 1

        yield (
            first_line + i,
            first_line + j - 1,
            "\n".join(lines[i:j]),
        )

        if j >= len(lines):
            break

        i = max(i + 1, j - SECTION_OVERLAP)


def make_artifact(
    kind,
    name,
    path,
    language,
    start,
    end,
    code,
    complete=True,
):
    return {
        "artifact_type": kind,
        "name": name,
        "parameters": "",
        "file": path,
        "language": language,
        "start_line": start,
        "end_line": end,
        "code": code,
        "calls": [],
        "imports": [],
        "content_complete": complete,
    }


def enrich_artifact(item):
    if item["artifact_type"] in {
        "function",
        "source_section",
        "class",
    }:
        return enrich_function(item)

    item["context_tags"] = []
    item["purpose_keywords"] = re.findall(
        r"[a-zA-Z][a-zA-Z0-9]*",
        item["file"].replace("_", " ").replace("/", " "),
    )[:40]

    return item


def add_sections(
    chunks,
    lines,
    path,
    language,
    start_line=1,
    kind="source_section",
):
    for start, end, code in split_sections(lines, start_line):
        item = make_artifact(
            kind,
            f"{path} (lines {start}-{end})",
            path,
            language,
            start,
            end,
            code,
        )
        chunks.append(enrich_artifact(item))


# =====================================================
# 4. BUILD UNIFIED REPOSITORY INDEX
# =====================================================

def build_code_chunks(repo_path):
    files = collect_repository_files(repo_path)
    chunks = []
    language_counts = {}

    for file in files:
        language = detect_index_language(file)
        relative_path = file.relative_to(repo_path).as_posix()

        try:
            content = file.read_text(encoding="utf-8")

            if "\x00" in content:
                continue

            lines = content.splitlines()

            if not lines:
                continue

            code_language = detect_language(file)
            functions = []
            file_imports = []
            root = None

            if code_language:
                try:
                    root = parse_source(content, code_language)

                    functions = extract_functions(
                        root,
                        content,
                        relative_path,
                        language=code_language,
                    )

                    file_imports = extract_imports(root)

                except Exception as exc:
                    print(
                        f"Could not parse {relative_path} "
                        f"as {code_language}: {exc}"
                    )

            # File-level overview.
            overview = (
                f"File: {relative_path}\n"
                f"Type: {language}\n"
            )

            if file_imports:
                overview += (
                    "Imports: "
                    + ", ".join(file_imports)
                    + "\n"
                )

            if functions:
                overview += (
                    "Functions: "
                    + ", ".join(
                        function["name"]
                        for function in functions[:50]
                    )
                    + "\n"
                )

            overview += (
                "Opening lines:\n"
                + "\n".join(lines[:15])
            )

            chunks.append(
                enrich_artifact(
                    make_artifact(
                        "file",
                        file.name,
                        relative_path,
                        language,
                        1,
                        min(len(lines), 15),
                        overview,
                        complete=False,
                    )
                )
            )

            if code_language:
                # Class and struct declarations.
                class_types = {
                    "class_definition",
                    "class_declaration",
                    "class_specifier",
                    "struct_specifier",
                    "impl_item",
                }

                stack = [root] if root is not None else []

                while stack:
                    node = stack.pop()
                    stack.extend(reversed(node.children))

                    if node.type not in class_types:
                        continue

                    name_node = node.child_by_field_name("name")

                    if name_node is None:
                        continue

                    source_bytes = content.encode("utf-8")

                    name = source_bytes[
                        name_node.start_byte:name_node.end_byte
                    ].decode("utf-8")

                    first = node.start_point[0] + 1
                    last = min(node.end_point[0] + 1, first + 4)

                    header = "\n".join(lines[first - 1:last])

                    item = make_artifact(
                        "class",
                        name,
                        relative_path,
                        code_language,
                        first,
                        last,
                        header,
                        complete=False,
                    )

                    chunks.append(enrich_artifact(item))

                # Function-level records.
                for function in functions:
                    chunk = {
                        "artifact_type": "function",
                        "name": function["name"],
                        "parameters": function["parameters"],
                        "file": function["file"],
                        "language": code_language,
                        "start_line": function["start_line"],
                        "end_line": function["end_line"],
                        "code": function["code"],
                        "calls": extract_calls(
                            function["node"],
                            language=code_language,
                        ),
                        "imports": file_imports,
                        "content_complete": True,
                    }

                    chunks.append(enrich_function(chunk))

                # Top-level code outside extracted functions.
                covered_lines = set()

                for function in functions:
                    covered_lines.update(
                        range(
                            max(1, function["start_line"]),
                            min(
                                len(lines),
                                function["end_line"],
                            ) + 1,
                        )
                    )

                i = 1

                while i <= len(lines):
                    if i in covered_lines:
                        i += 1
                        continue

                    j = i

                    while j <= len(lines) and j not in covered_lines:
                        j += 1

                    gap = lines[i - 1:j - 1]

                    if any(line.strip() for line in gap):
                        add_sections(
                            chunks,
                            gap,
                            relative_path,
                            code_language,
                            i,
                        )

                    i = j

            else:
                # Documents and configuration files.
                if (
                    len(lines) <= SECTION_LINES
                    and len(content) <= MAX_SECTION_CHARS
                ):
                    item = make_artifact(
                        "document",
                        file.name,
                        relative_path,
                        language,
                        1,
                        len(lines),
                        content,
                    )
                    chunks.append(enrich_artifact(item))

                else:
                    add_sections(
                        chunks,
                        lines,
                        relative_path,
                        language,
                        kind="document_section",
                    )

            language_counts[language] = (
                language_counts.get(language, 0) + 1
            )

        except (OSError, UnicodeError) as exc:
            print(f"Skipping {relative_path}: {exc}")

        except Exception as exc:
            print(f"Could not index {relative_path}: {exc}")

    print(
        f"Indexed {len(files)} eligible files."
    )
    print(
        f"Created {len(chunks)} searchable artifacts."
    )
    print(
        f"File type counts: {language_counts}"
    )

    return chunks


# =====================================================
# 5. SAVE CODE CHUNKS
# =====================================================

def save_chunks(chunks, output_path=OUTPUT_PATH):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"Saved {len(chunks)} artifacts to {output_path}"
    )


# =====================================================
# 6. COMPLETE GITHUB INGESTION (WITH REPO MAP)
# =====================================================

def build_chunks_with_repo_map(
    repo_path,
    repo_name=None,
    use_llm_summaries=False,
    on_progress=None,
):
    """Index a local repository folder and attach hierarchical map summaries."""
    base_chunks = build_code_chunks(repo_path)

    if not base_chunks:
        return [], None

    repo_map = build_repository_map(
        base_chunks,
        repo_name=repo_name or Path(repo_path).name,
    )

    if use_llm_summaries:
        from app.summarizer import enrich_repo_map_with_llm

        repo_map, stats = enrich_repo_map_with_llm(
            repo_map,
            base_chunks,
            on_progress=on_progress,
        )
        repo_map["summary_stats"] = stats

    summary_chunks = build_summary_artifacts(repo_map)

    return base_chunks + summary_chunks, repo_map


def ingest_github_repo_with_map(
    repo_url,
    use_llm_summaries=False,
    on_progress=None,
):
    """Clone a public GitHub repo, build artifacts, and return (chunks, repo_map, temp_dir)."""
    repo_path, temp_dir = clone_github_repo(repo_url)

    try:
        chunks, repo_map = build_chunks_with_repo_map(
            repo_path,
            repo_name=repo_path.name,
            use_llm_summaries=use_llm_summaries,
            on_progress=on_progress,
        )

        if not chunks:
            raise ValueError(
                "No supported repository content found. "
                "Check whether the repository contains supported files."
            )

        return chunks, repo_map, temp_dir

    except Exception:
        shutil.rmtree(
            temp_dir,
            ignore_errors=True,
        )
        raise


def ingest_github_repo(repo_url):
    """Backward-compatible wrapper returning (chunks, temp_dir)."""
    chunks, _repo_map, temp_dir = ingest_github_repo_with_map(repo_url)
    return chunks, temp_dir