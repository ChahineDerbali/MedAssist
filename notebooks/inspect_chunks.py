from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.csv"

def main():
    df = pd.read_csv(CHUNKS_CSV_PATH)
    print("Total chunks:", len(df))
    print("\nUnique patient_ids:")
    print(df["patient_id"].unique())

    print("\nSample rows:")
    print(df[["chunk_id", "patient_id", "doc_id", "doc_type"]].head(10))

if __name__ == "__main__":
    main()
