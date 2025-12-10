from src.nlp_pipeline.summarize import load_clean_index, summarize_patient

df = load_clean_index()
summary_subset = summarize_patient(
    df,
    patient_id="walker",
    mode="clinician",
    doc_types_filter=["Discharge Summary", "Radiology Report"],
)
print(summary_subset)
