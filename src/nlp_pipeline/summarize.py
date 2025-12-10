from pathlib import Path
from typing import Literal, List, Optional

import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "doc_index_clean.csv"
SUMMARY_DOC_DIR = PROJECT_ROOT / "data" / "processed" / "summaries" / "documents"
SUMMARY_PATIENT_DIR = PROJECT_ROOT / "data" / "processed" / "summaries" / "patients"


# ---------- LLM + prompts ----------


def get_llm():
    """Central place to change model/backend later."""
    return Ollama(model="llama3")  # or "mistral", etc.


def build_doc_summary_prompt(
    mode: Literal["clinician", "patient"] = "clinician",
) -> PromptTemplate:
    """Prompt for summarizing a single document."""
    if mode == "clinician":
        template = """
            You are a clinical text summarization assistant.

            Summarize the following medical document for a clinician in 5–8 sentences.
            Use the document type and patient info to guide the summary focus.

            Patient ID: {patient_id}
            Document ID: {doc_id}
            Document type: {doc_type}

            Document text:
            ```text
            {text}
            """
    else:
        template = """
        You are a medical explainer for patients.

        Summarize the following medical document in simple, clear language (5–8 sentences).
        Use the document type and patient info to guide what is important to mention.

        Patient ID: {patient_id}
        Document ID: {doc_id}
        Document type: {doc_type}

        Document text:
        {text}"""

    return PromptTemplate.from_template(template)


def build_patient_summary_prompt(
    mode: Literal["clinician", "patient"] = "clinician",
) -> PromptTemplate:
    """Prompt for summarizing all documents of a patient (multi-doc summary)."""
    if mode == "clinician":
        template = """
            You are a clinical summarization assistant.

            You are given multiple medical documents for the same patient
            (from emergency department notes, admission notes, lab reports, radiology reports,
            progress notes, discharge summaries, etc.).

            Based on ALL of these documents, write an integrated summary in 8–12 sentences.
            Focus on:
            - main diagnoses and problems
            - key clinical events over time (timeline)
            - important labs/imaging and their impact
            - treatments and interventions
            - discharge/follow-up plan if present
            If some information is missing, do not invent it.
            Patient ID: {patient_id}
            Documents: {combined_text}
            """
    else:
        template = """
            You are a medical explainer for patients.
            You are given several medical documents for the same patient
            (over the course of a hospital stay and follow-up visits).
            Write a single, integrated explanation in 8–12 sentences in simple language.
            Explain:
            the main health problems
            important tests and what they showed
            major treatments or procedures
            how the patient's situation changed over time
            what the patient needs to do after this (if mentioned)
            Avoid jargon where possible. Do not invent information.
            Patient ID: {patient_id}
            Documents:
            {combined_text}
            """
    return PromptTemplate.from_template(template)


def load_clean_index() -> pd.DataFrame:
    if not CLEAN_INDEX_PATH.exists():
        raise FileNotFoundError(f"Clean index not found at {CLEAN_INDEX_PATH}")
    return pd.read_csv(CLEAN_INDEX_PATH)


def read_clean_text(rel_path: str) -> str:
    path = PROJECT_ROOT / rel_path
    return path.read_text(encoding="utf-8")


def summarize_single_document(
    df_index: pd.DataFrame,
    patient_id: str,
    doc_id: str,
    mode: Literal["clinician", "patient"] = "clinician",
) -> str:
    """
    Summarize one specific document (patient_id, doc_id).
    Uses the document metadata in the prompt.
    """
    llm = get_llm()
    prompt = build_doc_summary_prompt(mode=mode)
    row = df_index[
        (df_index["patient_id"] == patient_id) & (df_index["doc_id"] == doc_id)
    ]
    if row.empty:
        raise ValueError(
            f"No document found for patient_id={patient_id}, doc_id={doc_id}"
        )
    row = row.iloc[0]

    doc_type = row.get("doc_type", "unknown")
    text = read_clean_text(row["clean_text_path"])

    chain = prompt | llm
    summary = chain.invoke(
        {
            "patient_id": patient_id,
            "doc_id": doc_id,
            "doc_type": doc_type,
            "text": text,
        }
    )
    return summary.strip()


def save_single_doc_summary(
    patient_id: str, doc_id: str, summary: str, mode: str
) -> Path:
    SUMMARY_DOC_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{patient_id}_{doc_id}summary{mode}.txt"
    path = SUMMARY_DOC_DIR / filename
    path.write_text(summary, encoding="utf-8")
    return path


def build_patient_combined_text(
    df_index: pd.DataFrame,
    patient_id: str,
    doc_types_filter: Optional[List[str]] = None,
) -> str:
    """
    Combine multiple documents for a patient into one big string,
    with clear section headers per document.
    Optionally filter by doc_type list.
    """
    subset = df_index[df_index["patient_id"] == patient_id].copy()
    if subset.empty:
        raise ValueError(f"No documents found for patient_id={patient_id}")
    # Optional filter by doc_type
    if doc_types_filter is not None:
        subset = subset[subset["doc_type"].isin(doc_types_filter)]
        if subset.empty:
            raise ValueError(
                f"No documents for patient_id={patient_id} matching doc_types={doc_types_filter}"
            )

    # Sort by doc_order to preserve chronological order (or by date later)
    if "doc_order" in subset.columns:
        subset = subset.sort_values("doc_order")

    parts = []
    for _, row in subset.iterrows():
        doc_id = row["doc_id"]
        doc_type = row.get("doc_type", "unknown")
        text = read_clean_text(row["clean_text_path"])

        header = f"[DOCUMENT {row.get('doc_order', '')} – {doc_type} – {doc_id}]"
        parts.append(header)
        parts.append(text)
        parts.append("")  # blank line

    combined_text = "\n".join(parts)
    return combined_text


def summarize_patient(
    df_index: pd.DataFrame,
    patient_id: str,
    mode: Literal["clinician", "patient"] = "clinician",
    doc_types_filter: Optional[List[str]] = None,
) -> str:
    """
    Summarize the whole patient case:
    - optionally restricted to certain doc types (e.g. ['Discharge Summary','Lab Report'])
    - otherwise all documents for that patient.
    """
    llm = get_llm()
    prompt = build_patient_summary_prompt(mode=mode)
    combined_text = build_patient_combined_text(df_index, patient_id, doc_types_filter)

    chain = prompt | llm
    summary = chain.invoke(
        {
            "patient_id": patient_id,
            "combined_text": combined_text,
        }
    )
    return summary.strip()


def save_patient_summary(
    patient_id: str, summary: str, mode: str, suffix: str = ""
) -> Path:
    SUMMARY_PATIENT_DIR.mkdir(parents=True, exist_ok=True)
    suffix_part = f"_{suffix}" if suffix else ""
    filename = f"{patient_id}summary{mode}{suffix_part}.txt"
    path = SUMMARY_PATIENT_DIR / filename
    path.write_text(summary, encoding="utf-8")
    return path


def run_example_batch():
    """
    Example driver: show how to use the functions.
    In real life you could turn this into a CLI or API, but this is enough to start.
    """
    df = load_clean_index()

    # Example 1: summarize ONE document for ONE patient
    example_patient = df["patient_id"].iloc[0]
    example_doc = df[df["patient_id"] == example_patient]["doc_id"].iloc[0]

    print(f"Summarizing single document: patient={example_patient}, doc={example_doc}")
    doc_summary = summarize_single_document(
        df, example_patient, example_doc, mode="clinician"
    )
    path_doc_summary = save_single_doc_summary(
        example_patient, example_doc, doc_summary, mode="clinician"
    )
    print(f"Saved single-document summary to {path_doc_summary}")

    # Example 2: summarize ALL documents for that patient (integrated case summary)
    print(f"\nSummarizing all documents for patient={example_patient}")
    patient_summary = summarize_patient(df, example_patient, mode="clinician")
    path_patient_summary = save_patient_summary(
        example_patient, patient_summary, mode="clinician"
    )
    print(f"Saved patient-level summary to {path_patient_summary}")

    # Example 3: only certain doc types, e.g. Discharge + Lab
    print(f"\nSummarizing selected docs for patient={example_patient}")
    selected_summary = summarize_patient(
        df,
        example_patient,
        mode="clinician",
        doc_types_filter=["Discharge Summary", "Lab Report"],
    )
    path_selected_summary = save_patient_summary(
        example_patient, selected_summary, mode="clinician", suffix="discharge_lab"
    )
    print(f"Saved selected-doc-type patient summary to {path_selected_summary}")


if __name__ == "__main__":
    run_example_batch()
