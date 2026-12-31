"""Hierarchical repository context layer.

Builds a project-wide structural map from indexed repository artifacts:
1. Project inventory (directory tree, languages, entry points, docs/configs).
2. Resolved cross-file dependency graph (internal imports + call-graph links).
3. Layered summaries (file -> module/directory -> project overview) stored as
   searchable, citable artifacts with explicit source references.
4. Question scope router (architecture | cross_file | symbol) so retrieval and
   context assembly match the breadth of the user's question.
"""

from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import re

from app.call_graph import build_call_graph, function_id


REPO_MAP_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "repo_map.json"
)

ENTRY_POINT_FILENAMES = {
    "main.py", "app.py", "web_app.py", "server.py", "cli.py",
    "manage.py", "wsgi.py", "asgi.py", "__main__.py",
    "index.js", "index.ts", "index.jsx", "index.tsx",
    "main.js", "main.ts", "server.js", "server.ts", "app.js", "app.ts",
    "main.go", "main.rs", "lib.rs", "main.java", "application.java",
    "main.cpp", "main.cc", "main.cxx",
}

CONFIG_DOC_FILENAMES = {
    "readme.md", "readme.rst", "readme.txt", "readme",
    "requirements.txt", "pyproject.toml", "setup.py", "setup.cfg",
    "package.json", "tsconfig.json", "cargo.toml", "go.mod",
    "pom.xml", "build.gradle", "cmakelists.txt", "makefile",
    "dockerfile", "docker-compose.yml", "docker-compose.yaml",
    ".env.example",
}

CODE_EXTENSIONS = (
    ".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".go", ".rs", ".java", ".cpp", ".cc", ".cxx", ".h", ".hpp",
)

ROLE_KEYWORDS = (
    ("test", ("test", "tests", "spec", "fixture", "mock")),
    ("entry_point", ("main", "cli", "web_app", "app", "server", "wsgi", "asgi")),
    ("ui", ("ui", "web", "view", "page", "component", "frontend", "template")),
    ("api", ("api", "route", "router", "endpoint", "handler", "controller")),
    ("retrieval", ("retriev", "search", "rank", "index", "embed", "vector")),
    ("ingestion", ("ingest", "parse", "parser", "crawl", "load", "extract", "clone")),
    ("generation", ("generat", "prompt", "llm", "chat", "model", "answer")),
    ("graph", ("graph", "flow", "dataflow", "call_graph", "dep", "tree")),
    ("config", ("config", "setting", "env", "constant", "schema")),
    ("util", ("util", "helper", "common", "shared", "tool")),
)

ARCHITECTURE_PATTERNS = (
    r"\bhow does (?:this|the) (?:project|repo|repository|codebase|app|system) work\b",
    r"\bwhat does (?:this|the) (?:project|repo|repository|codebase|app|system) do\b",
    r"\b(?:high[- ]level|overall|project|repo|repository|codebase)\s+overview\b",
    r"\barchitecture\b",
    r"\bproject structure\b",
    r"\bfolder structure\b",
    r"\bdirectory structure\b",
    r"\bfile structure\b",
    r"\bmain execution flow\b",
    r"\bexecution flow\b",
    r"\bentry ?points?\b",
    r"\bmodules?\b",
    r"\bcomponents?\b",
    r"\bhow (?:is|are) (?:it|everything|the project|the codebase|files?) (?:organized|structured|connected)\b",
    r"\bexplain the (?:project|repo|repository|codebase|app|system|pipeline|workflow)\b",
    r"\bwalk me through (?:the|this) (?:project|repo|repository|codebase|app)\b",
    r"\bwhere (?:do i|should i) start\b",
    r"\bsummariz(?:e|ing) (?:the|this) (?:project|repo|repository|codebase)\b",
    r"\bdependencies\b",
    r"\btech stack\b",
)

CROSS_FILE_PATTERNS = (
    r"\bconnect(?:s|ed|ion)?\b",
    r"\binteract(?:s|ion)?\b",
    r"\bdata[- ]?flow\b",
    r"\bcontrol[- ]?flow\b",
    r"\bend[- ]to[- ]end\b",
    r"\bpipeline\b",
    r"\bworkflow\b",
    r"\bacross files?\b",
    r"\bmulti[- ]?file\b",
    r"\btrace\b",
    r"\bwho calls\b",
    r"\bwhere is .+ (?:called|used|imported)\b",
    r"\bdepends on\b",
    r"\bimported by\b",
    r"\bflow from\b",
)

EXACT_SYMBOL_PATTERN = re.compile(
    r"(?<![\w:])([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)\s*\("
)


# =====================================================
# PATH & TEXT HELPERS
# =====================================================

def normalize_path(path):
    return str(PurePosixPath(str(path or "").replace("\\", "/"))).lstrip("./")


def module_name_for_path(path):
    normalized = normalize_path(path)
    parent = str(PurePosixPath(normalized).parent)
    return "<root>" if parent in ("", ".") else parent


def truncate_text(text, max_chars):
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


# =====================================================
# IMPORT & ENTRY-POINT PARSING
# =====================================================

def extract_import_targets(import_statements):
    """Extract raw module/header names from raw import statement strings."""
    targets = []
    for stmt in import_statements or []:
        text = str(stmt).strip()
        if not text:
            continue

        # Python: from pkg.sub import x, y
        m = re.match(r"^from\s+(\.*[\w.]+)\s+import\b", text)
        if m:
            targets.append(m.group(1))
            continue

        # Python: import a.b as c, d
        m = re.match(r"^import\s+(.+)$", text)
        if m and ";" not in text and "{" not in text and '"' not in text and "'" not in text:
            for part in m.group(1).split(","):
                mod = part.strip().split()[0] if part.strip() else ""
                if mod:
                    targets.append(mod)
            continue

        # JS / TS / ESM: import ... from './foo' | import './foo'
        m = re.search(r"""from\s+['"]([^'"]+)['"]""", text)
        if m:
            targets.append(m.group(1))
            continue

        # JS CommonJS: require('./foo')
        m = re.search(r"""require\s*\(\s*['"]([^'"]+)['"]\s*\)""", text)
        if m:
            targets.append(m.group(1))
            continue

        # C / C++: #include "path/to/header.h" or <header.h>
        m = re.search(r"""#include\s*["<]([^">]+)[">]""", text)
        if m:
            targets.append(m.group(1))
            continue

        # Rust: use crate::foo::bar;
        m = re.match(r"^use\s+(?:crate::|self::|super::)?([\w:]+)", text)
        if m:
            targets.append(m.group(1).replace("::", "/"))
            continue

        # Go / Java quoted or dotted imports
        m = re.search(r"""["']([^"']+)["']""", text)
        if m:
            targets.append(m.group(1))
            continue

        m = re.match(r"^import\s+(?:static\s+)?([\w.]+)\s*;", text)
        if m:
            targets.append(m.group(1))

    return list(dict.fromkeys(targets))


def _candidate_internal_paths(source_file, raw_target):
    """Generate possible repo-relative POSIX paths for an import target."""
    src_dir = PurePosixPath(source_file).parent
    target = raw_target.strip()
    if not target:
        return []

    # Strip trailing wildcard / alias noise
    target = target.rstrip(".*")

    candidates = []

    # Relative JS/TS or Python dotted relative imports
    if target.startswith("."):
        if target.startswith(("./", "../")):
            base = (src_dir / target).as_posix()
            # Manual posix normalization for '..'
            parts = []
            for p in base.split("/"):
                if p in ("", "."):
                    continue
                if p == "..":
                    if parts:
                        parts.pop()
                else:
                    parts.append(p)
            rel_base = "/".join(parts)
            candidates.append(rel_base)
        else:
            dots = len(target) - len(target.lstrip("."))
            rest = target.lstrip(".").replace(".", "/")
            base_parts = list(src_dir.parts)
            if dots > 1:
                base_parts = base_parts[: max(0, len(base_parts) - (dots - 1))]
            rel_base = "/".join([p for p in base_parts if p] + ([rest] if rest else []))
            candidates.append(rel_base)
    else:
        candidates.append(target)
        if "." in target and "/" not in target:
            candidates.append(target.replace(".", "/"))
        # Relative C/C++ include from same folder
        candidates.append(normalize_path(src_dir / target))

    expanded = []
    for cand in candidates:
        c = normalize_path(cand)
        if not c:
            continue
        expanded.append(c)
        if not any(c.endswith(ext) for ext in CODE_EXTENSIONS):
            for ext in CODE_EXTENSIONS:
                expanded.append(c + ext)
            expanded.append(f"{c}/__init__.py")
            expanded.append(f"{c}/index.js")
            expanded.append(f"{c}/index.ts")
            expanded.append(f"{c}/index.tsx")
    return list(dict.fromkeys(expanded))


def resolve_internal_imports(source_file, import_statements, all_files_set, basename_index):
    """Split imports into (internal_repo_files, external_targets)."""
    internal = []
    external = []

    for raw in extract_import_targets(import_statements):
        matched_file = None
        for candidate in _candidate_internal_paths(source_file, raw):
            if candidate in all_files_set and candidate != source_file:
                matched_file = candidate
                break

        if matched_file is None and "/" in raw:
            # Suffix fallback for C/C++ headers like include/foo.h
            raw_norm = normalize_path(raw)
            for repo_file in all_files_set:
                if repo_file != source_file and repo_file.endswith("/" + raw_norm):
                    matched_file = repo_file
                    break

        if matched_file is None and raw.endswith((".h", ".hpp")):
            matches = basename_index.get(PurePosixPath(raw).name, [])
            matches = [m for m in matches if m != source_file]
            if len(matches) == 1:
                matched_file = matches[0]

        if matched_file:
            if matched_file not in internal:
                internal.append(matched_file)
        else:
            if raw not in external:
                external.append(raw)

    return sorted(internal), external


def infer_file_role(file_path, artifact_types, functions, opening_text):
    """Infer a lightweight, grounded role label for a source file."""
    norm = normalize_path(file_path).lower()
    name = PurePosixPath(norm).name
    combined_fn = " ".join(f.get("name", "").lower() for f in functions[:10])
    sample = f"{norm} {combined_fn}"

    if name in ENTRY_POINT_FILENAMES or re.search(
        r'if\s+__name__\s*==\s*["\']__main__["\']|\b(?:int|void|fn|func)\s+main\s*\(',
        opening_text,
    ):
        return "entry_point"
    if name in CONFIG_DOC_FILENAMES:
        return "config_or_doc"
    if "/tests/" in f"/{norm}" or name.startswith("test_") or name.endswith("_test.py"):
        return "test"

    for role, keywords in ROLE_KEYWORDS:
        if any(k in norm for k in keywords):
            return role
    for role, keywords in ROLE_KEYWORDS:
        if any(k in sample for k in keywords):
            return role
    if "document" in artifact_types or "document_section" in artifact_types:
        return "documentation"
    return "module"


def is_entry_point_file(file_path, functions, code_samples):
    name = PurePosixPath(normalize_path(file_path)).name.lower()
    if name in ENTRY_POINT_FILENAMES:
        return True
    if any(f.get("name", "").split("::")[-1] == "main" for f in functions):
        return True
    joined = "\n".join(code_samples)
    if re.search(r'if\s+__name__\s*==\s*["\']__main__["\']', joined):
        return True
    return False


# =====================================================
# DIRECTORY TREE BUILDER
# =====================================================

def build_directory_tree(file_paths, max_lines=90):
    """Build a compact ASCII directory tree for prompt grounding."""
    tree = {}
    for path in sorted(set(normalize_path(p) for p in file_paths)):
        parts = [p for p in path.split("/") if p]
        node = tree
        for part in parts:
            node = node.setdefault(part, {})

    lines = []

    def render(node, prefix=""):
        items = sorted(node.items(), key=lambda kv: (len(kv[1]) == 0, kv[0].lower()))
        for idx, (name, children) in enumerate(items):
            if len(lines) >= max_lines:
                return
            is_last = idx == len(items) - 1
            connector = "`-- " if is_last else "|-- "
            suffix = "/" if children else ""
            lines.append(f"{prefix}{connector}{name}{suffix}")
            if children:
                child_prefix = prefix + ("    " if is_last else "|   ")
                render(children, child_prefix)

    render(tree)
    total_files = len(set(file_paths))
    if len(lines) >= max_lines:
        lines.append(f"... ({total_files} total indexed files)")
    return "\n".join(lines)


# =====================================================
# BUILD HIERARCHICAL REPOSITORY MAP
# =====================================================

def build_repository_map(artifacts, repo_name=None):
    """Construct the full hierarchical repository map from base artifacts.

    Returns a dict with:
      - repo_name
      - directory_tree
      - languages
      - entry_points
      - key_docs
      - file_summaries (dict path -> summary dict)
      - module_summaries (dict module_dir -> summary dict)
      - dependency_graph (dict path -> {imports_internal, imported_by, calls_files})
      - hub_files (list of {file, fan_in, fan_out})
      - project_overview_text (compact human/LLM readable overview)
    """
    base_artifacts = [
        item for item in (artifacts or [])
        if item.get("artifact_type") not in {
            "project_overview", "module_summary", "file_summary"
        }
    ]

    if not base_artifacts:
        return {
            "repo_name": repo_name or "repository",
            "directory_tree": "",
            "languages": {},
            "entry_points": [],
            "key_docs": [],
            "file_summaries": {},
            "module_summaries": {},
            "dependency_graph": {},
            "hub_files": [],
            "project_overview_text": "No repository artifacts indexed.",
        }

    # Group artifacts by file
    by_file = defaultdict(list)
    for item in base_artifacts:
        fpath = normalize_path(item.get("file", ""))
        if fpath:
            by_file[fpath].append(item)

    all_files = sorted(by_file.keys())
    all_files_set = set(all_files)

    basename_index = defaultdict(list)
    for fpath in all_files:
        basename_index[PurePosixPath(fpath).name].append(fpath)

    # Function call graph -> aggregate to cross-file call edges
    function_artifacts = [
        item for item in base_artifacts
        if item.get("artifact_type", "function") == "function"
    ]
    call_graph = build_call_graph(function_artifacts)
    id_to_file = {
        function_id(fn): normalize_path(fn.get("file", ""))
        for fn in function_artifacts
    }
    cross_file_calls = defaultdict(set)
    for caller_id, callees in call_graph.items():
        caller_file = id_to_file.get(caller_id)
        if not caller_file:
            continue
        for callee_id in callees:
            callee_file = id_to_file.get(callee_id)
            if callee_file and callee_file != caller_file:
                cross_file_calls[caller_file].add(callee_file)

    # Build file-level summaries and internal dependency edges
    file_summaries = {}
    dependency_graph = {}
    imported_by = defaultdict(set)
    language_counts = defaultdict(int)
    entry_points = []
    key_docs = []

    for fpath in all_files:
        items = by_file[fpath]
        language = next(
            (str(i.get("language", "unknown")).lower() for i in items if i.get("language")),
            "unknown",
        )
        language_counts[language] += 1

        functions = [i for i in items if i.get("artifact_type") == "function"]
        classes = [i for i in items if i.get("artifact_type") == "class"]
        artifact_types = sorted({i.get("artifact_type", "function") for i in items})
        raw_imports = []
        tags = set()
        code_samples = []
        max_line = 0

        for item in items:
            raw_imports.extend(item.get("imports", []) or [])
            tags.update(item.get("context_tags", []) or [])
            end_line = int(item.get("end_line") or 0)
            if end_line > max_line:
                max_line = end_line
            if len(code_samples) < 3:
                code_samples.append(str(item.get("code", ""))[:1200])

        # Also extract imports from file-overview artifact text if present
        raw_imports = list(dict.fromkeys(raw_imports))
        internal_imports, external_imports = resolve_internal_imports(
            fpath, raw_imports, all_files_set, basename_index
        )
        for dep in internal_imports:
            imported_by[dep].add(fpath)

        role = infer_file_role(fpath, artifact_types, functions, "\n".join(code_samples))
        is_entry = is_entry_point_file(fpath, functions, code_samples)
        if is_entry and fpath not in entry_points:
            entry_points.append(fpath)

        fname_lower = PurePosixPath(fpath).name.lower()
        if fname_lower in CONFIG_DOC_FILENAMES:
            key_docs.append(fpath)

        key_functions = [
            f"{fn.get('name', '')}{fn.get('parameters', '')}"
            for fn in functions[:20]
            if fn.get("name")
        ]
        class_names = [
            cls.get("name", "")
            for cls in classes[:15]
            if cls.get("name")
        ]

        file_summaries[fpath] = {
            "file": fpath,
            "module": module_name_for_path(fpath),
            "language": language,
            "role": role,
            "is_entry_point": is_entry,
            "lines": max_line,
            "classes": class_names,
            "functions": key_functions,
            "function_count": len(functions),
            "tags": sorted(tags)[:8],
            "imports_internal": internal_imports,
            "imports_external": external_imports[:12],
            "imported_by": [],
            "calls_files": sorted(cross_file_calls.get(fpath, set())),
        }

        dependency_graph[fpath] = {
            "imports_internal": internal_imports,
            "imported_by": [],
            "calls_files": sorted(cross_file_calls.get(fpath, set())),
        }

    # Backfill reverse dependency edges and hub metrics
    hub_files = []
    for fpath in all_files:
        rev = sorted(imported_by.get(fpath, set()))
        file_summaries[fpath]["imported_by"] = rev
        dependency_graph[fpath]["imported_by"] = rev
        calls_out = dependency_graph[fpath]["calls_files"]
        imports_out = dependency_graph[fpath]["imports_internal"]
        fan_in = len(rev)
        fan_out = len(set(imports_out) | set(calls_out))
        if fan_in > 0 or fan_out > 0:
            hub_files.append({
                "file": fpath,
                "fan_in": fan_in,
                "fan_out": fan_out,
                "role": file_summaries[fpath]["role"],
            })

    hub_files.sort(key=lambda x: (x["fan_in"], x["fan_out"], x["file"]), reverse=True)

    # Build module/directory summaries
    by_module = defaultdict(list)
    for fpath in all_files:
        by_module[module_name_for_path(fpath)].append(file_summaries[fpath])

    module_summaries = {}
    for mod, files in sorted(by_module.items()):
        mod_languages = sorted({f["language"] for f in files})
        mod_tags = sorted({t for f in files for t in f["tags"]})[:10]
        mod_roles = sorted({f["role"] for f in files})
        mod_symbols = []
        for f in files:
            for c in f["classes"][:5]:
                mod_symbols.append(f"class {c} ({PurePosixPath(f['file']).name})")
            for fn in f["functions"][:5]:
                fn_short = fn.split("(")[0]
                mod_symbols.append(f"{fn_short}() ({PurePosixPath(f['file']).name})")

        external_deps = sorted({
            module_name_for_path(dep)
            for f in files
            for dep in (f["imports_internal"] + f["calls_files"])
            if module_name_for_path(dep) != mod
        })

        module_summaries[mod] = {
            "module": mod,
            "file_count": len(files),
            "function_count": sum(f["function_count"] for f in files),
            "languages": mod_languages,
            "roles": mod_roles,
            "tags": mod_tags,
            "files": [f["file"] for f in files],
            "key_symbols": mod_symbols[:18],
            "depends_on_modules": external_deps[:10],
        }

    # Grab a compact README excerpt if present
    readme_excerpt = ""
    for doc_path in key_docs:
        if PurePosixPath(doc_path).name.lower().startswith("readme"):
            doc_items = [
                i for i in by_file[doc_path]
                if i.get("artifact_type") in {"document", "document_section"}
            ]
            if doc_items:
                readme_excerpt = truncate_text(doc_items[0].get("code", ""), 600)
                break

    directory_tree = build_directory_tree(all_files)

    # Compose compact human/LLM-readable project overview
    lines = [
        f"Repository: {repo_name or 'repository'}",
        f"Total indexed files: {len(all_files)}",
        f"Total functions: {len(function_artifacts)}",
        "Languages: " + ", ".join(
            f"{lang} ({count})"
            for lang, count in sorted(language_counts.items(), key=lambda x: -x[1])
        ),
    ]
    if entry_points:
        lines.append("Entry points: " + ", ".join(entry_points[:10]))
    if key_docs:
        lines.append("Key docs/configs: " + ", ".join(key_docs[:12]))
    if hub_files:
        top_hubs = [
            f"{h['file']} (imported_by={h['fan_in']}, deps={h['fan_out']})"
            for h in hub_files[:8]
        ]
        lines.append("Core hub files: " + "; ".join(top_hubs))

    lines.append("\nDirectory structure:")
    lines.append(directory_tree)

    lines.append("\nModules:")
    for mod, info in list(module_summaries.items())[:20]:
        dep_note = (
            f" -> depends on: {', '.join(info['depends_on_modules'])}"
            if info["depends_on_modules"]
            else ""
        )
        lines.append(
            f"- {mod} ({info['file_count']} files, {info['function_count']} funcs, "
            f"roles={', '.join(info['roles'][:4])}){dep_note}"
        )

    if readme_excerpt:
        lines.append("\nREADME excerpt:")
        lines.append(readme_excerpt)

    project_overview_text = "\n".join(lines)

    return {
        "repo_name": repo_name or "repository",
        "directory_tree": directory_tree,
        "languages": dict(language_counts),
        "entry_points": entry_points,
        "key_docs": key_docs,
        "file_summaries": file_summaries,
        "module_summaries": module_summaries,
        "dependency_graph": dependency_graph,
        "hub_files": hub_files,
        "project_overview_text": project_overview_text,
    }


# =====================================================
# CONVERT MAP TO SEARCHABLE, CITABLE ARTIFACTS
# =====================================================

def build_summary_artifacts(repo_map):
    """Turn the hierarchical repo map into searchable RAG artifacts."""
    summary_chunks = []

    llm_overview = repo_map.get("llm_project_summary", "")
    overview_text = repo_map.get("project_overview_text", "")
    if llm_overview:
        overview_text = f"Architecture Summary:\n{llm_overview}\n\n" + overview_text
    if overview_text:
        summary_chunks.append({
            "artifact_type": "project_overview",
            "name": f"Project Overview ({repo_map.get('repo_name', 'repository')})",
            "parameters": "",
            "file": "PROJECT_OVERVIEW",
            "language": "markdown",
            "start_line": 1,
            "end_line": max(1, len(overview_text.splitlines())),
            "code": overview_text,
            "calls": [],
            "imports": [],
            "context_tags": ["architecture", "overview", "project_map"],
            "purpose_keywords": [
                "architecture", "overview", "structure", "project",
                "repository", "modules", "entry", "dependencies", "flow",
            ],
            "content_complete": True,
        })

    for mod, info in repo_map.get("module_summaries", {}).items():
        text_lines = [
            f"Module: {mod}",
        ]
        if info.get("llm_summary"):
            text_lines.append(f"Summary: {info['llm_summary']}")
        text_lines.extend([
            f"Files ({info['file_count']}): {', '.join(info['files'][:20])}",
            f"Languages: {', '.join(info['languages'])}",
            f"Roles: {', '.join(info['roles'])}",
            f"Functions count: {info['function_count']}",
        ])
        if info["key_symbols"]:
            text_lines.append("Key symbols: " + ", ".join(info["key_symbols"]))
        if info["depends_on_modules"]:
            text_lines.append("Depends on modules: " + ", ".join(info["depends_on_modules"]))
        if info["tags"]:
            text_lines.append("Concept tags: " + ", ".join(info["tags"]))
        body = "\n".join(text_lines)

        summary_chunks.append({
            "artifact_type": "module_summary",
            "name": f"Module: {mod}",
            "parameters": "",
            "file": f"{mod}/" if mod != "<root>" else "<root>/",
            "language": "markdown",
            "start_line": 1,
            "end_line": len(text_lines),
            "code": body,
            "calls": [],
            "imports": info["depends_on_modules"],
            "context_tags": sorted(set(info["tags"] + ["architecture", "module_summary"])),
            "purpose_keywords": [
                t.lower()
                for t in re.findall(r"[A-Za-z][A-Za-z0-9]*", f"{mod} {' '.join(info['files'])} {' '.join(info['roles'])}")
                if len(t) > 2
            ][:35],
            "content_complete": True,
        })

    for fpath, info in repo_map.get("file_summaries", {}).items():
        text_lines = [
            f"File Summary: {fpath}",
            f"Module: {info['module']} | Language: {info['language']} | Role: {info['role']} | Lines: {info['lines']}",
        ]
        if info["is_entry_point"]:
            text_lines.append("Entry point: Yes")
        if info["classes"]:
            text_lines.append("Classes: " + ", ".join(info["classes"]))
        if info["functions"]:
            text_lines.append("Functions: " + ", ".join(info["functions"]))
        if info["imports_internal"]:
            text_lines.append("Internal imports: " + ", ".join(info["imports_internal"]))
        if info["imported_by"]:
            text_lines.append("Imported by: " + ", ".join(info["imported_by"]))
        if info["calls_files"]:
            text_lines.append("Calls into files: " + ", ".join(info["calls_files"]))
        if info["imports_external"]:
            text_lines.append("External deps: " + ", ".join(info["imports_external"]))
        body = "\n".join(text_lines)

        summary_chunks.append({
            "artifact_type": "file_summary",
            "name": f"Summary: {fpath}",
            "parameters": "",
            "file": fpath,
            "language": info["language"],
            "start_line": 1,
            "end_line": max(1, info["lines"]),
            "code": body,
            "calls": info["calls_files"],
            "imports": info["imports_internal"],
            "context_tags": sorted(set(info["tags"] + [info["role"], "file_summary"])),
            "purpose_keywords": [
                t.lower()
                for t in re.findall(r"[A-Za-z][A-Za-z0-9]*", f"{fpath} {info['role']} {' '.join(info['classes'])}")
                if len(t) > 2
            ][:35],
            "content_complete": True,
        })

    return summary_chunks


# =====================================================
# QUESTION SCOPE ROUTING & COMPACT MAP FORMATTING
# =====================================================

def classify_query_scope(question):
    """Classify a user query into 'architecture', 'cross_file', or 'symbol'."""
    q = str(question or "").strip().lower()
    if not q:
        return "symbol"

    has_explicit_call = bool(EXACT_SYMBOL_PATTERN.search(str(question or "")))

    for pattern in ARCHITECTURE_PATTERNS:
        if re.search(pattern, q):
            return "architecture"

    for pattern in CROSS_FILE_PATTERNS:
        if re.search(pattern, q):
            return "cross_file"

    if has_explicit_call:
        return "symbol"

    # Broad generic questions without a specific code identifier
    broad_tokens = {
        "architecture", "overview", "structure", "repo", "repository",
        "project", "codebase", "system", "modules", "summary", "explain",
    }
    words = set(re.findall(r"[a-z]+", q))
    if len(words.intersection(broad_tokens)) >= 2 and "_" not in q:
        return "architecture"

    return "symbol"


def format_map_context(repo_map, scope="architecture", focus_files=None, max_chars=4200):
    """Format a compact, grounded Repository Map block for the LLM prompt."""
    if not repo_map:
        return ""

    focus_files = [normalize_path(f) for f in (focus_files or []) if f]

    if scope == "architecture":
        overview = repo_map.get("project_overview_text", "")
        llm_overview = repo_map.get("llm_project_summary", "")
        if llm_overview:
            overview = f"Architecture Summary:\n{llm_overview}\n\n" + overview
        mod_lines = []
        for mod, info in list(repo_map.get("module_summaries", {}).items())[:12]:
            if info.get("llm_summary"):
                mod_lines.append(f"- {mod}: {info['llm_summary']}")
        if mod_lines:
            overview += "\n\nModule Summaries (LLM, hash-cached):\n" + "\n".join(mod_lines)
        return truncate_text(overview, max_chars)

    lines = [
        f"Repository: {repo_map.get('repo_name', 'repository')} "
        f"({sum(repo_map.get('languages', {}).values())} indexed files)"
    ]
    if repo_map.get("entry_points"):
        lines.append("Entry points: " + ", ".join(repo_map["entry_points"][:6]))

    dep_graph = repo_map.get("dependency_graph", {})
    file_summaries = repo_map.get("file_summaries", {})

    if focus_files:
        lines.append("\nRelevant file relationships:")
        for fpath in list(dict.fromkeys(focus_files))[:8]:
            info = file_summaries.get(fpath)
            deps = dep_graph.get(fpath, {})
            if not info and not deps:
                continue
            role = info.get("role", "module") if info else "module"
            parts = [f"- {fpath} [{role}]"]
            if deps.get("imports_internal"):
                parts.append(f"imports: {', '.join(deps['imports_internal'][:5])}")
            if deps.get("imported_by"):
                parts.append(f"imported_by: {', '.join(deps['imported_by'][:5])}")
            if deps.get("calls_files"):
                parts.append(f"calls_files: {', '.join(deps['calls_files'][:5])}")
            lines.append(" | ".join(parts))

    if scope == "cross_file" and repo_map.get("module_summaries"):
        lines.append("\nModule dependencies:")
        for mod, info in list(repo_map["module_summaries"].items())[:12]:
            dep_part = (
                f" -> {', '.join(info['depends_on_modules'][:6])}"
                if info.get("depends_on_modules")
                else ""
            )
            summary_part = (
                f" | {truncate_text(info['llm_summary'], 180)}"
                if info.get("llm_summary")
                else ""
            )
            if dep_part or summary_part:
                lines.append(f"- {mod}{dep_part}{summary_part}")

    return truncate_text("\n".join(lines), max_chars)


def save_repo_map(repo_map, output_path=REPO_MAP_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(repo_map, f, indent=2, ensure_ascii=False)
    return output_path


def load_repo_map(path=REPO_MAP_PATH):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
