from pathlib import Path

from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama


def main():
    # 1) Pick a document to test with: use one of your cleaned text files
    project_root = Path(__file__).resolve().parents[1]  # adjust if needed
    sample_doc_path = project_root / "data" / "processed" / "clean_text"
    # take the first file we find
    sample_file = next(sample_doc_path.glob("*.txt"))
    text = sample_file.read_text(encoding="utf-8")

    # 2) Define the LLM (Ollama + llama3)
    llm = Ollama(model="llama3")

    # 3) Define a prompt template
    template = """
    You are a clinical text summarization assistant.

    Summarize the following medical document in a concise way (5–8 sentences).
    Focus on:
    - main diagnosis or problem
    - key findings
    - important treatments
    - relevant lab or imaging results
    - discharge plan or follow up if present

    Document:
    ```text
    {text}
    Summary:
    """
    prompt = PromptTemplate.from_template(template)
    # 4) Build the chain: prompt → llm
    chain = prompt | llm

    # 5) Invoke chain
    print(f"Summarizing: {sample_file.name}")
    summary = chain.invoke({"text": text})
    print("====== SUMMARY ======")
    print(summary)


if __name__ == "__main__":
    main()
