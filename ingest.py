"""
ingest.py — Run this once (or whenever you update policy documents).
Loads PDFs from ./docs, chunks them, embeds with nomic-embed-text,
and persists to a local Chroma vector store.
"""

import os
import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

DOCS_DIR = "./docs"
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_documents(docs_dir: str):
    """Load all PDFs from the docs directory."""
    docs_path = Path(docs_dir)
    if not docs_path.exists() or not any(docs_path.glob("*.pdf")):
        print(f"ERROR: No PDF files found in '{docs_dir}/'")
        print("Please add your bank policy PDFs to the docs/ folder and re-run.")
        sys.exit(1)

    print(f"Loading PDFs from '{docs_dir}/' ...")
    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )
    documents = loader.load()
    print(f"  Loaded {len(documents)} pages from {len(set(d.metadata['source'] for d in documents))} file(s).")
    return documents


def chunk_documents(documents):
    """Split documents into overlapping chunks."""
    print(f"Chunking documents (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"  Created {len(chunks)} chunks.")
    return chunks


def embed_and_store(chunks):
    """Embed chunks using Ollama nomic-embed-text and store in Chroma."""
    print(f"Embedding with '{EMBED_MODEL}' via Ollama (this may take a few minutes) ...")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Test connection to Ollama before processing all chunks
    try:
        embeddings.embed_query("test")
    except Exception as e:
        print(f"\nERROR: Could not connect to Ollama. Is it running?")
        print(f"  Start it with: ollama serve")
        print(f"  Details: {e}")
        sys.exit(1)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name="bank_policies"
    )

    print(f"  Stored {vectorstore._collection.count()} embeddings in '{CHROMA_DIR}/'")
    return vectorstore


def main():
    print("=" * 55)
    print("  Bank Policy RAG — Document Ingestion")
    print("=" * 55)

    documents = load_documents(DOCS_DIR)
    chunks = chunk_documents(documents)
    embed_and_store(chunks)

    print("\nIngestion complete!")
    print(f"Run the chatbot with:  streamlit run app.py")
    print("=" * 55)


if __name__ == "__main__":
    main()