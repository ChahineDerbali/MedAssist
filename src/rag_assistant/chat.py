from pathlib import Path
from typing import Optional, Dict, Any

from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain.chains import RetrievalQA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "data" / "indexes" / "chroma_default"


def get_llm():
    """
    LLM used for answering questions.
    """
    return Ollama(model="llama3")  # or other model you pulled with Ollama


def get_embeddings():
    """
    Open-source sentence-transformers model for semantic embeddings.
    'all-MiniLM-L6-v2' is light and good enough to start.
    """
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    return HuggingFaceEmbeddings(model_name=model_name)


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


def get_vectorstore() -> Chroma:
    """
    Load vector store (Chroma) from disk.
    """
    return load_vectorstore()


def get_retriever(patient_id: Optional[str] = None):
    """
    Build a retriever.
    If patient_id is given, restrict search to chunks with that patient_id.
    """
    vs = get_vectorstore()

    if patient_id is not None:
        retriever = vs.as_retriever(
            search_kwargs={
                "k": 4,
                "filter": {"patient_id": patient_id},
            }
        )
    else:
        retriever = vs.as_retriever(search_kwargs={"k": 4})
    return retriever


def build_qa_chain(patient_id: Optional[str] = None):
    """
    Build a RetrievalQA chain:
    question -> retrieve chunks -> LLM answer.
    """
    llm = get_llm()
    retriever = get_retriever(patient_id=patient_id)

    # You can choose chain_type="stuff" for a simple baseline
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
        chain_type_kwargs={
            "verbose": False,
            "document_variable_name": "context",
            "prompt": None,  # use default prompt or define your own later
        },
    )
    return qa_chain


def ask_question(question: str, patient_id: Optional[str] = None) -> Dict[str, Any]:
    """
    High-level function:
    - Build QA chain (optionally restricted to a patient)
    - Ask a question
    - Return answer + source chunk metadata
    """
    qa_chain = build_qa_chain(patient_id=patient_id)

    result = qa_chain.invoke({"query": question})
    answer = result["result"]
    source_docs = result["source_documents"]

    sources_info = []
    for doc in source_docs:
        meta = doc.metadata
        sources_info.append(
            {
                "patient_id": meta.get("patient_id"),
                "doc_id": meta.get("doc_id"),
                "doc_type": meta.get("doc_type"),
                "chunk_id": meta.get("chunk_id"),
                "chunk_order": meta.get("chunk_order"),
            }
        )

    return {"answer": answer, "sources": sources_info}


def demo_chat():
    """
    Simple CLI loop to test the RAG assistant.
    You can extend this or wrap it in an API later.
    """
    print("RAG Medical Assistant demo")
    print("You can optionally restrict to a patient_id, or press Enter to search all.")
    patient_id = input("Patient ID filter (or empty for all): ").strip() or None

    while True:
        question = input("\nQuestion (or 'exit'): ").strip()
        if question.lower() in {"exit", "quit"}:
            break

        result = ask_question(question, patient_id=patient_id)
        print("\n--- Answer ---")
        print(result["answer"])
        print("\n--- Sources ---")
        for s in result["sources"]:
            print(
                f"patient={s['patient_id']}, doc={s['doc_id']}, "
                f"type={s['doc_type']}, chunk={s['chunk_id']}"
            )


if __name__ == "__main__":
    demo_chat()
