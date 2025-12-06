import re
from pathlib import Path

import pandas as pd


# ---------- CONFIG ----------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_INDEX_PATH = PROJECT_ROOT / "data" / "interim" / "doc_index.csv"
CLEAN_TEXT_DIR = PROJECT_ROOT / "data" / "processed" / "clean_text"
OUTPUT_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "doc_index_clean.csv"


def load_doc_index() -> pd.DataFrame:
    if not INTERIM_INDEX_PATH.exists():
        raise FileNotFoundError(f"doc_index not found at {INTERIM_INDEX_PATH}")
    df = pd.read_csv(INTERIM_INDEX_PATH)
    return df


def clean_document_text(raw_text: str) -> str:
    """
    Basic, conservative cleaning:
    - normalize line endings
    - strip trailing spaces
    - collapse multiple empty lines
    - normalize repeated spaces inside lines
    We avoid aggressive changes that might destroy structure.
    """
    # Normalize newlines
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip spaces at line ends
    lines = [line.rstrip() for line in text.split("\n")]

    # Remove trailing/leading empty lines
    while lines and lines[0].strip() == "":
        lines.pop(0)
    while lines and lines[-1].strip() == "":
        lines.pop()

    # Collapse multiple empty lines to max 2 in a row
    cleaned_lines = []
    empty_count = 0
    for line in lines:
        if line.strip() == "":
            empty_count += 1
        else:
            empty_count = 0

        # keep at most 2 consecutive empty lines
        if empty_count <= 2:
            cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # normalize multiple spaces inside a line (but keep single spaces)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def preprocess_all_docs():
    """
    - Load doc_index.csv from data/interim
    - For each document:
        - read its raw text file
        - clean the text
        - save cleaned text to data/processed/clean_text
        - compute basic stats
    - Save an enriched index at data/processed/doc_index_clean.csv
    """
    CLEAN_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_doc_index()

    # New columns we will add
    clean_paths = []
    num_chars = []
    num_lines = []
    num_words = []

    for _, row in df.iterrows():
        text_rel_path = row["text_path"]  # e.g. "data/interim/text/patient_doc01.txt"
        text_path = PROJECT_ROOT / text_rel_path

        if not text_path.exists():
            raise FileNotFoundError(f"Text file not found: {text_path}")

        raw_text = text_path.read_text(encoding="utf-8")
        cleaned_text = clean_document_text(raw_text)

        # Define output path for cleaned text
        # We reuse doc_id to build a stable filename
        doc_id = row["doc_id"]
        clean_filename = f"{doc_id}_clean.txt"
        clean_path = CLEAN_TEXT_DIR / clean_filename

        clean_path.write_text(cleaned_text, encoding="utf-8")

        # Collect stats
        clean_paths.append(str(clean_path.relative_to(PROJECT_ROOT)))
        num_chars.append(len(cleaned_text))
        num_lines.append(cleaned_text.count("\n") + 1 if cleaned_text else 0)
        num_words.append(len(cleaned_text.split()))

    # Attach new columns
    df["clean_text_path"] = clean_paths
    df["num_chars"] = num_chars
    df["num_lines"] = num_lines
    df["num_words"] = num_words

    # Save new index
    df.to_csv(OUTPUT_INDEX_PATH, index=False)
    print(f"Saved cleaned index to {OUTPUT_INDEX_PATH}")
    print(f"Cleaned texts saved in {CLEAN_TEXT_DIR}")


if __name__ == "__main__":
    preprocess_all_docs()
