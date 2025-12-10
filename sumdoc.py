from src.nlp_pipeline.summarize import load_clean_index, summarize_single_document

df = load_clean_index()
summary = summarize_single_document(
    df, patient_id="carter", doc_id="carter_doc03", mode="clinician"
)
print(summary)
