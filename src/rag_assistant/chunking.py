from pathlib import Path
from typing import List

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "doc_index_clean.csv"
CHUNKS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.csv"


def load_clean_index() -> pd.DataFrame:
    if not CLEAN_INDEX_PATH.exists():
        raise FileNotFoundError(f"Clean index not found at {CLEAN_INDEX_PATH}")
    return pd.read_csv(CLEAN_INDEX_PATH)


def read_clean_text(rel_path: str) -> str:
    path = PROJECT_ROOT / rel_path
    return path.read_text(encoding="utf-8")


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    RAG-oriented splitter:
    - chunk_size: ~1000 characters (tunable)
    - chunk_overlap: ~200 characters to preserve context
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " "],
    )


def create_chunks_for_document(
    patient_id: str,
    doc_id: str,
    doc_type: str,
    text: str,
    splitter: RecursiveCharacterTextSplitter,
) -> List[dict]:
    """
    Split a single document into chunks and return a list of dicts
    with metadata for each chunk.
    """
    raw_chunks = splitter.split_text(text)
    chunks = []

    for i, chunk_text in enumerate(raw_chunks):
        chunk_id = f"{doc_id}_chunk{i:03d}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "patient_id": patient_id,
                "doc_id": doc_id,
                "doc_type": doc_type,
                "chunk_order": i,
                "text": chunk_text,
                "num_chars": len(chunk_text),
                "approx_num_words": len(chunk_text.split()),
            }
        )

    return chunks


def run_chunking():
    """
    - Load doc_index_clean.csv
    - For each document:
        - read cleaned text
        - split into chunks
        - collect all chunks into a single CSV
    """
    df = load_clean_index()
    splitter = get_text_splitter()

    all_chunks = []

    for _, row in df.iterrows():
        patient_id = row["patient_id"]
        doc_id = row["doc_id"]
        doc_type = row.get("doc_type", "unknown")
        clean_text_path = row["clean_text_path"]

        print(f"Chunking patient={patient_id}, doc={doc_id} ...")
        text = read_clean_text(clean_text_path)

        doc_chunks = create_chunks_for_document(
            patient_id=patient_id,
            doc_id=doc_id,
            doc_type=doc_type,
            text=text,
            splitter=splitter,
        )
        all_chunks.extend(doc_chunks)

    df_chunks = pd.DataFrame(all_chunks)
    df_chunks.to_csv(CHUNKS_CSV_PATH, index=False)
    print(f"Saved chunks metadata to {CHUNKS_CSV_PATH}")
    print(f"Total chunks: {len(all_chunks)}")


if __name__ == "__main__":
    run_chunking()
