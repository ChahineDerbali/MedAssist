from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Literal

import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "doc_index_clean.csv"
ENTITIES_DIR = PROJECT_ROOT / "data" / "processed" / "entities"
ENTITIES_INDEX_PATH = (
    PROJECT_ROOT / "data" / "processed" / "doc_index_with_entities.csv"
)


# ---------- LLM + prompt ----------


def get_llm():
    """
    Central place to configure the LLM for extraction.
    You can later switch model or backend here.
    """
    return Ollama(model="llama3")  # or "mistral", etc.


def build_extraction_prompt() -> PromptTemplate:
    """
    Prompt asking the LLM to return STRICT JSON with a fixed schema.
    """
    template = """
        You are an information extraction assistant for clinical documents.

        Given the following medical document, extract key clinical entities and values
        into a STRICT JSON object with this exact structure:

        {{
        "patient_id": "<string>",
        "doc_id": "<string>",
        "doc_type": "<string>",
        "diagnoses": [
            {{"name": "<string>", "status": "<string or null>"}}
        ],
        "medications": [
            {{
            "name": "<string>",
            "dose": "<string or null>",
            "frequency": "<string or null>",
            "route": "<string or null>",
            "start_date": "<string or null>",
            "end_date": "<string or null>"
            }}
        ],
        "labs": [
            {{
            "test_name": "<string>",
            "value": "<string or null>",
            "unit": "<string or null>",
            "interpretation": "<string or null>",
            "date": "<string or null>"
            }}
        ],
        "procedures": [
            {{
            "name": "<string>",
            "date": "<string or null>",
            "result_summary": "<string or null>"
            }}
        ],
        "allergies": [
            {{
            "substance": "<string>",
            "reaction": "<string or null>"
            }}
        ],
        "timing": {{
            "admission_date": "<string or null>",
            "discharge_date": "<string or null>"
        }},
        "other_important_findings": [
            "<string>"
        ]
        }}

        Rules:
        - If a field is not mentioned, use null or an empty list as appropriate.
        - Use strings for dates as they appear in the text (do NOT invent formats).
        - Do NOT invent entities that are not clearly supported by the text.
        - The entire response MUST be valid JSON. No extra text before or after the JSON.

        Patient ID: {patient_id}
        Document ID: {doc_id}
        Document type: {doc_type}

        Document text:
        ```text
        {text}
        """
    return PromptTemplate.from_template(template)


def load_clean_index() -> pd.DataFrame:
    if not CLEAN_INDEX_PATH.exists():
        raise FileNotFoundError(f"Clean index not found at {CLEAN_INDEX_PATH}")
    return pd.read_csv(CLEAN_INDEX_PATH)


def read_clean_text(rel_path: str) -> str:
    path = PROJECT_ROOT / rel_path
    return path.read_text(encoding="utf-8")


def extract_entities_for_document(
    patient_id: str,
    doc_id: str,
    doc_type: str,
    text: str,
) -> dict:
    """
    Call the LLM to extract entities for one document and return a Python dict.
    """
    llm = get_llm()
    prompt = build_extraction_prompt()
    chain = prompt | llm
    raw = chain.invoke(
        {
            "patient_id": patient_id,
            "doc_id": doc_id,
            "doc_type": doc_type,
            "text": text,
        }
    ).strip()

    # Try to parse JSON. If parsing fails, keep raw text as 'raw_output'.
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {
            "patient_id": patient_id,
            "doc_id": doc_id,
            "doc_type": doc_type,
            "diagnoses": [],
            "medications": [],
            "labs": [],
            "procedures": [],
            "allergies": [],
            "timing": {"admission_date": None, "discharge_date": None},
            "other_important_findings": [],
            "raw_output": raw,
            "parse_error": True,
        }

    return data


def save_entities_json(patient_id: str, doc_id: str, entities: dict) -> Path:
    ENTITIES_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{patient_id}_{doc_id}_entities.json"
    path = ENTITIES_DIR / filename
    path.write_text(json.dumps(entities, indent=2), encoding="utf-8")
    return path


def run_batch_extraction():
    """
    - Load doc_index_clean.csv
    - For each document:
    - read cleaned text
    - call extraction LLM
    - save entities JSON
    - Save a new doc_index_with_entities.csv with 'entities_path'
    """
    df = load_clean_index()
    entities_paths = []

    for _, row in df.iterrows():
        patient_id = row["patient_id"]
        doc_id = row["doc_id"]
        doc_type = row.get("doc_type", "unknown")
        clean_text_path = row["clean_text_path"]

        print(f"Extracting entities: patient={patient_id}, doc={doc_id} ...")
        text = read_clean_text(clean_text_path)

        entities = extract_entities_for_document(
            patient_id=patient_id,
            doc_id=doc_id,
            doc_type=doc_type,
            text=text,
        )

        path = save_entities_json(patient_id, doc_id, entities)
        entities_paths.append(str(path.relative_to(PROJECT_ROOT)))

    df["entities_path"] = entities_paths
    df.to_csv(ENTITIES_INDEX_PATH, index=False)
    print(f"Saved index with entities to {ENTITIES_INDEX_PATH}")


if __name__ == "__main__":
    run_batch_extraction()
