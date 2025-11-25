import re
from pathlib import Path

import pdfplumber
import pandas as pd

# ---------- CONFIG ----------

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)  # goes up from src/nlp_pipeline to project root
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
TEXT_OUTPUT_DIR = PROJECT_ROOT / "data" / "interim" / "text"
INDEX_PATH = PROJECT_ROOT / "data" / "interim" / "doc_index.csv"


def extract_patient_id_from_filename(pdf_path: Path) -> str:
    name = pdf_path.stem
    match = re.search(r"patient_(.+)$", name)
    if not match:
        return name
    return match.group(1)


def read_pdf_to_text(pdf_path: Path) -> str:
    all_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            all_text.append(page_text)
    return "\n\n".join(all_text)


def split_into_documents(full_text: str):
    pattern = r"===== DOCUMENT\s+(\d+):\s*(.+?)\s*====="
    matches = list(re.finditer(pattern, full_text))

    if not matches:
        return [{"doc_order": 1, "doc_type": "unknown", "text": full_text.strip()}]

    documents = []
    for i, match in enumerate(matches):
        doc_order = int(match.group(1))
        doc_type = match.group(2).strip()

        start_idx = match.end()

        if i + 1 < len(matches):
            end_idx = matches[i + 1].start()
        else:
            end_idx = len(full_text)

        doc_text = full_text[start_idx:end_idx].strip()
        documents.append(
            {"doc_order": doc_order, "doc_type": doc_type, "text": doc_text}
        )

    return documents


def ingest_all_pdfs():
    TEXT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    index_rows = []

    pdf_files = sorted(DATA_RAW_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {DATA_RAW_DIR}")
        return

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name} ...")

        patient_id = extract_patient_id_from_filename(pdf_path)
        full_text = read_pdf_to_text(pdf_path)
        docs = split_into_documents(full_text)

        for doc in docs:
            doc_order = doc["doc_order"]
            doc_type = doc["doc_type"]
            doc_text = doc["text"]

            doc_id = f"{patient_id}_doc{doc_order:02d}"

            text_filename = f"{doc_id}.txt"
            text_path = TEXT_OUTPUT_DIR / text_filename
            text_path.write_text(doc_text, encoding="utf-8")

            index_rows.append(
                {
                    "patient_id": patient_id,
                    "doc_id": doc_id,
                    "doc_order": doc_order,
                    "doc_type": doc_type,
                    "source_pdf": str(pdf_path.relative_to(PROJECT_ROOT)),
                    "text_path": str(text_path.relative_to(PROJECT_ROOT)),
                }
            )

    df_index = pd.DataFrame(index_rows)
    df_index = df_index.sort_values(["patient_id", "doc_order"])
    df_index.to_csv(INDEX_PATH, index=False)
    print(f"Saved document index to {INDEX_PATH}")


if __name__ == "__main__":
    ingest_all_pdfs()
