from pathlib import Path

import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.csv"
CHROMA_DIR = PROJECT_ROOT / "data" / "indexes" / "chroma_default"


def load_chunks() -> pd.DataFrame:
    if not CHUNKS_CSV_PATH.exists():
        raise FileNotFoundError(f"Chunks CSV not found at {CHUNKS_CSV_PATH}")
    return pd.read_csv(CHUNKS_CSV_PATH)


def get_embeddings():
    """
    Open-source sentence-transformers model for semantic embeddings.
    'all-MiniLM-L6-v2' is light and good enough to start.
    """
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    return HuggingFaceEmbeddings(model_name=model_name)


def build_vectorstore():
    """
    - Load chunks.csv
    - Create embeddings for each chunk
    - Build a persistent Chroma vector store with metadata
    """
    df = load_chunks()
    texts = df["text"].tolist()

    metadatas = []
    for _, row in df.iterrows():
        metadatas.append(
            {
                "chunk_id": row["chunk_id"],
                "patient_id": row["patient_id"],
                "doc_id": row["doc_id"],
                "doc_type": row["doc_type"],
                "chunk_order": int(row["chunk_order"]),
            }
        )

    embeddings = get_embeddings()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Building Chroma index in {CHROMA_DIR} ...")

    _ = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=str(CHROMA_DIR),
    )

    print("Chroma index built and persisted.")


def load_vectorstore() -> Chroma:
    """
    Load an existing Chroma vector store from disk.
    You can reuse this in the chat module.
    """
    embeddings = get_embeddings()
    vs = Chroma(
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    return vs


if __name__ == "__main__":
    build_vectorstore()
