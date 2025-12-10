from src.nlp_pipeline.summarize import load_clean_index, summarize_patient

df = load_clean_index()
summary_all = summarize_patient(df, patient_id="morris", mode="clinician")
print(summary_all)
