
import json
import re
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = BASE_DIR / "data" / "code_chunks.json"
EMBEDDINGS_PATH = BASE_DIR / "data" / "embeddings.npy"
METADATA_PATH = BASE_DIR / "data" / "embedding_metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"

MAX_JSON_PATHS = 120
MAX_JSON_VALUES = 80
MAX_CODE_CHARS = 1800


# =====================================================
# SAFE TEXT HELPERS
# =====================================================

def safe_text(value):
    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        return ", ".join(
            safe_text(item)
            for item in value
            if item is not None
        )

    if isinstance(value, dict):
        return json.dumps(
            value,
            ensure_ascii=False
        )

    return str(value)


def normalize_language(language):
    return safe_text(language).lower().strip() or "unknown"


# =====================================================
# JSON STRUCTURE EXTRACTION
# =====================================================

def extract_json_information(code):
    """
    Extract searchable JSON paths, keys and scalar values.

    Works with complete JSON documents and partial JSON sections.
    Does not modify the original source code.
    """

    paths = []
    values = []
    structures = []

    def walk_json(obj, prefix="$"):

        if len(paths) >= MAX_JSON_PATHS:
            return

        if isinstance(obj, dict):

            structures.append(
                f"{prefix}: object with {len(obj)} keys"
            )

            for key, value in obj.items():

                key = str(key)
                current_path = f"{prefix}.{key}"

                paths.append(current_path)

                if isinstance(value, dict):
                    walk_json(value, current_path)

                elif isinstance(value, list):

                    structures.append(
                        f"{current_path}: array with {len(value)} items"
                    )

                    for index, item in enumerate(value[:10]):
                        walk_json(
                            item,
                            f"{current_path}[{index}]"
                        )

                else:
                    if len(values) < MAX_JSON_VALUES:
                        values.append(
                            f"{current_path} = {safe_text(value)}"
                        )

    try:

        parsed = json.loads(code)

        walk_json(parsed)

        return {
            "paths": paths[:MAX_JSON_PATHS],
            "values": values[:MAX_JSON_VALUES],
            "structures": structures[:MAX_JSON_PATHS]
        }

    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # Fallback for incomplete JSON sections and JSONC.

    keys = re.findall(
        r'"([^"]+)"\s*:',
        code
    )

    strings = re.findall(
        r'"([^"]+)"',
        code
    )

    numbers = re.findall(
        r'(?<![\w.])-?\d+(?:\.\d+)?',
        code
    )

    paths = list(dict.fromkeys(keys))[:MAX_JSON_PATHS]

    values = list(dict.fromkeys(
        strings + numbers
    ))[:MAX_JSON_VALUES]

    return {
        "paths": paths,
        "values": values,
        "structures": [
            "Partial JSON or JSONC content"
        ]
    }


# =====================================================
# PREPARE JSON SEARCHABLE TEXT
# =====================================================

def prepare_json_embedding_text(chunk, code):

    information = extract_json_information(code)

    paths = information["paths"]
    values = information["values"]
    structures = information["structures"]

    return f"""
JSON FILE INFORMATION:

File:
{safe_text(chunk.get("file"))}

Name:
{safe_text(chunk.get("name"))}

JSON Keys and Nested Paths:
{safe_text(paths)}

JSON Values:
{safe_text(values)}

JSON Structure:
{safe_text(structures)}

Available JSON Source:
{code[:MAX_CODE_CHARS]}
"""


# =====================================================
# PREPARE ENRICHED SEARCHABLE TEXT
# =====================================================

def prepare_embedding_text(chunk):

    artifact_type = safe_text(
        chunk.get("artifact_type", "function")
    )

    name = safe_text(chunk.get("name", ""))
    language = normalize_language(
        chunk.get("language", "")
    )

    parameters = safe_text(
        chunk.get("parameters", "")
    )

    file_path = safe_text(
        chunk.get("file", "")
    )

    calls = safe_text(chunk.get("calls", []))
    imports = safe_text(chunk.get("imports", []))

    context_tags = safe_text(
        chunk.get("context_tags", [])
    )

    purpose_keywords = safe_text(
        chunk.get("purpose_keywords", [])
    )

    code = safe_text(chunk.get("code", ""))

    # -------------------------------------------------
    # COMMON REPOSITORY INFORMATION
    # -------------------------------------------------

    common_context = f"""
Repository Artifact Type:
{artifact_type}

Name:
{name}

Programming Language / File Type:
{language}

File Location:
{file_path}

Context Tags:
{context_tags}

Related Search Keywords:
{purpose_keywords}
"""

    # -------------------------------------------------
    # FUNCTION INFORMATION
    # -------------------------------------------------

    if artifact_type == "function":

        artifact_context = f"""
Function Name:
{name}

Function Parameters:
{parameters}

Function Purpose:
{context_tags}

Imported Libraries and Modules:
{imports}

Functions Called:
{calls}

Function Source:
{code[:MAX_CODE_CHARS]}
"""

    # -------------------------------------------------
    # CLASS INFORMATION
    # -------------------------------------------------

    elif artifact_type == "class":

        artifact_context = f"""
Class Name:
{name}

Class Location:
{file_path}

Class Declaration:
{code[:MAX_CODE_CHARS]}
"""

    # -------------------------------------------------
    # JSON / JSONC INFORMATION
    # -------------------------------------------------

    elif language in {"json", "jsonc"}:

        artifact_context = prepare_json_embedding_text(
            chunk,
            code
        )

    # -------------------------------------------------
    # OTHER DOCUMENTS AND SOURCE SECTIONS
    # -------------------------------------------------

    else:

        artifact_context = f"""
Repository File Information:
{name}

File Content Type:
{artifact_type}

File Path:
{file_path}

Document or Source Content:
{code[:MAX_CODE_CHARS]}
"""

    # -------------------------------------------------
    # FINAL EMBEDDING TEXT
    # -------------------------------------------------

    return f"""
{common_context}

{artifact_context}
"""


# =====================================================
# GENERATE EMBEDDINGS
# =====================================================

def main():

    print("Loading code chunks...")

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Code chunks not found: {CHUNKS_PATH}. "
            "Run ingestion before generating embeddings."
        )

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        chunks = json.load(f)

    if not isinstance(chunks, list) or not chunks:
        print("No valid code chunks found!")
        return

    print("Total code chunks:", len(chunks))

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("\nPreparing enriched searchable text...")

    texts = [
        prepare_embedding_text(chunk)
        for chunk in chunks
    ]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    EMBEDDINGS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        EMBEDDINGS_PATH,
        embeddings
    )

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "model": MODEL_NAME,
                "functions": chunks
            },
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nEmbeddings generated successfully!")

    print("Embedding shape:", embeddings.shape)

    print("Total indexed artifacts:", len(chunks))

    print("Saved to:", EMBEDDINGS_PATH)

    print("Metadata saved to:", METADATA_PATH)


if __name__ == "__main__":
    main()
