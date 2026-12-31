
from functools import lru_cache


# =====================================================
# SUPPORTED LANGUAGES
# =====================================================

LANGUAGE_EXTENSIONS = {
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",

    ".py": "python",

    ".java": "java",

    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",

    ".ts": "typescript",
    ".tsx": "tsx",

    ".go": "go",

    ".rs": "rust",
}


FUNCTION_NODE_TYPES = {
    "cpp": {
        "function_definition",
    },
    "python": {
        "function_definition",
    },
    "java": {
        "method_declaration",
        "constructor_declaration",
    },
    "javascript": {
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "arrow_function",
        "function_expression",
    },
    "typescript": {
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "arrow_function",
        "function_expression",
    },
    "tsx": {
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "arrow_function",
        "function_expression",
    },
    "go": {
        "function_declaration",
        "method_declaration",
    },
    "rust": {
        "function_item",
    },
}


CALL_NODE_TYPES = {
    "call_expression",
    "call",
    "method_invocation",
}


# =====================================================
# PARSER MANAGEMENT
# =====================================================

@lru_cache(maxsize=16)
def get_language_parser(language):
    from tree_sitter_language_pack import get_parser

    try:
        return get_parser(language)
    except Exception as exc:
        raise ValueError(
            f"Tree-sitter parser is unavailable for "
            f"language '{language}': {exc}"
        ) from exc


def detect_language(file_path):
    from pathlib import Path

    extension = Path(file_path).suffix.lower()

    return LANGUAGE_EXTENSIONS.get(extension)


def parse_source(content, language):
    parser = get_language_parser(language)
    tree = parser.parse(content.encode("utf-8"))
    return tree.root_node


# =====================================================
# BACKWARD COMPATIBILITY
# =====================================================

def parse_cpp(content):
    return parse_source(content, "cpp")


# =====================================================
# NODE HELPERS
# =====================================================

def node_text(node):
    if node is None:
        return ""

    return node.text.decode("utf-8", errors="replace")


def get_name(node):
    if node is None:
        return None

    name_node = node.child_by_field_name("name")

    if name_node:
        return node_text(name_node)

    for child in node.children:
        if child.type in {
            "identifier",
            "field_identifier",
            "type_identifier",
            "qualified_identifier",
            "scoped_identifier",
            "operator_name",
            "operator",
        }:
            return node_text(child)

    return None


def get_parameters(node):
    if node is None:
        return "()"

    parameters = node.child_by_field_name("parameters")

    if parameters:
        return node_text(parameters)

    declarator = node.child_by_field_name("declarator")

    if declarator:
        parameters = declarator.child_by_field_name("parameters")

        if parameters:
            return node_text(parameters)

    def search(current):
        if current.type in {
            "parameter_list",
            "parameters",
            "formal_parameters",
            "formal_parameter_list",
            "lambda_parameters",
        }:
            return node_text(current)

        for child in current.children:
            result = search(child)

            if result:
                return result

        return None

    return search(node) or "()"


# =====================================================
# FUNCTION NAME EXTRACTION
# =====================================================

def extract_function_name(node, language):
    name = get_name(node)

    if name:
        return name

    # Arrow functions and anonymous function expressions
    # can inherit their name from the variable/property
    # that contains them.

    if node.type in {
        "arrow_function",
        "function_expression",
    }:

        parent = node.parent

        if parent:

            if parent.type in {
                "variable_declarator",
                "public_field_definition",
                "pair",
                "assignment_expression",
            }:

                candidate = (
                    parent.child_by_field_name("name")
                    or parent.child_by_field_name("left")
                    or parent.child_by_field_name("key")
                )

                if candidate:
                    return node_text(candidate)

    # C++ fallback
    if language == "cpp":
        for child in node.children:
            if child.type == "function_declarator":
                return get_name(child)

    return None


# =====================================================
# FUNCTION EXTRACTION
# =====================================================

def extract_functions(root, content, file_path, language="cpp"):

    if language not in FUNCTION_NODE_TYPES:
        raise ValueError(
            f"Unsupported language: {language}"
        )

    functions = []
    supported_nodes = FUNCTION_NODE_TYPES[language]

    def walk(node):

        if node.type in supported_nodes:

            name = extract_function_name(
                node,
                language
            )

            if name:

                functions.append({
                    "name": name,
                    "parameters": get_parameters(node),
                    "file": file_path,
                    "language": language,
                    "start_line": node.start_point.row + 1,
                    "end_line": node.end_point.row + 1,
                    "code": node_text(node),
                    "node": node,
                })

                # Avoid extracting nested functions twice.
                # Nested definitions can be added separately
                # in a future enhancement.
                return

        for child in node.children:
            walk(child)

    walk(root)

    return functions


# =====================================================
# FUNCTION CALL EXTRACTION
# =====================================================

def extract_calls(function_node, language="cpp"):

    calls = []

    def walk(node):

        if node.type in CALL_NODE_TYPES:

            function_part = (
                node.child_by_field_name("function")
                or node.child_by_field_name("name")
            )

            if function_part:

                name = node_text(function_part)

                if name:
                    calls.append(name)

        for child in node.children:
            walk(child)

    walk(function_node)

    return list(dict.fromkeys(calls))


# =====================================================
# IMPORT EXTRACTION
# =====================================================

IMPORT_NODE_TYPES = {
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "use_declaration",
    "include_directive",
}


def extract_imports(root):

    imports = []

    def walk(node):

        if node.type in IMPORT_NODE_TYPES:
            imports.append(node_text(node))

        for child in node.children:
            walk(child)

    walk(root)

    return list(dict.fromkeys(imports))
