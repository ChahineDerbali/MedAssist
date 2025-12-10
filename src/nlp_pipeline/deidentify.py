from pathlib import Path

import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "doc_index_clean.csv"
DEID_DIR = PROJECT_ROOT / "data" / "processed" / "deidentified_text"
DEID_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "doc_index_deidentified.csv"


# ---------- LLM + prompt ----------


def get_llm():
    """
    Reuse or adjust the same model as other NLP steps.
    """
    return Ollama(model="llama3")


def build_deid_prompt() -> PromptTemplate:
    """
    Prompt to produce a de-identified version of the document.
    """
    template = """
        You are a clinical text de-identification assistant.

        Given the following medical document, return the SAME document but with
        all personal identifiers removed or replaced by placeholders.

        Replace or remove:
        - patient names
        - clinician names
        - hospital or clinic names
        - phone numbers
        - email addresses
        - street addresses
        - ID numbers, medical record numbers
        - dates of birth and other clearly identifying dates (keep year only if needed)

        Use placeholders like:
        - [PATIENT_NAME], [DOCTOR_NAME], [HOSPITAL], [PHONE], [EMAIL], [ADDRESS], [ID]

        Keep:
        - all clinical content, diagnoses, medications, labs, and medical details.
        - the original formatting and structure as much as reasonably possible.

        Important:
        - Do NOT add explanations.
        - Do NOT summarize.
        - Output only the modified clinical text, nothing else.

        Original document:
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


def deidentify_text(text: str) -> str:
    """
    Call the LLM to de-identify a single document.
    """
    llm = get_llm()
    prompt = build_deid_prompt()
    chain = prompt | llm
    deid = chain.invoke({"text": text})
    return deid.strip()


def save_deidentified_text(patient_id: str, doc_id: str, deid_text: str) -> Path:
    DEID_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{patient_id}_{doc_id}_deid.txt"
    path = DEID_DIR / filename
    path.write_text(deid_text, encoding="utf-8")
    return path


def run_batch_deidentification():
    """
    - Load doc_index_clean.csv
    - For each document:
    - read cleaned text
    - de-identify with LLM
    - save de-identified text
    - Save new index with 'deid_text_path'
    """
    df = load_clean_index()
    deid_paths = []

    for _, row in df.iterrows():
        patient_id = row["patient_id"]
        doc_id = row["doc_id"]
        clean_text_path = row["clean_text_path"]

        print(f"De-identifying: patient={patient_id}, doc={doc_id} ...")
        text = read_clean_text(clean_text_path)

        deid_text = deidentify_text(text)
        path = save_deidentified_text(patient_id, doc_id, deid_text)
        deid_paths.append(str(path.relative_to(PROJECT_ROOT)))

    df["deid_text_path"] = deid_paths
    df.to_csv(DEID_INDEX_PATH, index=False)
    print(f"Saved de-identified index to {DEID_INDEX_PATH}")


if __name__ == "__main__":
    run_batch_deidentification()
