# 🏦 Bank Policy RAG Chatbot

<img width="1679" height="907" alt="Screenshot 2026-03-18 010459" src="https://github.com/user-attachments/assets/b4e5fa9d-dbbe-4f1a-b374-9142f4a95a42" />


A fully local, privacy-first chatbot that answers questions from bank policy documents using Retrieval-Augmented Generation (RAG). No API keys. No data leaves your machine.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-green)
![Ollama](https://img.shields.io/badge/Ollama-local-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

---

## How It Works

RAG solves a key problem: LLMs don't know your internal documents. Instead of stuffing entire PDFs into a prompt, RAG finds the most relevant passages first, then lets the LLM answer strictly from those.

**Indexing phase (run once)**
```
PDF documents → chunking → embedding → ChromaDB vector store
```

**Query phase (every user question)**
```
Question → embed → similarity search → top chunks → prompt → LLM → answer + citations
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | Llama 3.2 via Ollama (local) |
| Embeddings | nomic-embed-text via Ollama |
| Vector DB | ChromaDB (persisted to disk) |
| Orchestration | LangChain (LCEL) |
| UI | Streamlit |

---

## Prerequisites

**1. Install Ollama**

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows — download from https://ollama.com/download/windows
```

**2. Pull the required models**

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

---

## Quickstart

**1. Clone the repo**

```bash
git clone https://github.com/your-username/bank-policy-rag.git
cd bank-policy-rag
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (Command Prompt)
.venv\Scripts\activate.bat

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add your policy documents**

Place your PDF files in the `docs/` folder:

```
docs/
├── loan_policy.pdf
├── kyc_guide.pdf
└── terms_and_conditions.pdf
```

> Don't have real docs yet? Use the sample documents in `sample_docs/` to test:
> ```bash
> cp sample_docs/*.pdf docs/
> ```

**5. Start Ollama**

```bash
ollama serve
```

**6. Index your documents**

```bash
python ingest.py
```

**7. Launch the chatbot**

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Project Structure

```
bank-policy-rag/
│
├── app.py              # Streamlit chat UI
├── ingest.py           # Document ingestion pipeline
├── rag_chain.py        # RAG retrieval + generation logic
├── requirements.txt    # Python dependencies
│
├── docs/               # Place your PDF policy files here (gitignored)
└── sample_docs/        # Sample bank policy PDFs for testing
```

---

## Configuration

Key settings are at the top of each file:

**`ingest.py`**
```python
CHUNK_SIZE = 500        # tokens per chunk
CHUNK_OVERLAP = 50      # overlap between chunks
EMBED_MODEL = "nomic-embed-text"
```

**`rag_chain.py`**
```python
TOP_K = 2               # number of chunks to retrieve
LLM_MODEL = "llama3.2"  # swap to "llama3.2:1b" for faster CPU inference
NUM_PREDICT = 256       # max tokens in response
```

---

## Performance Tips

- **GPU**: If you have an Nvidia GPU, Ollama uses it automatically — response time drops from ~2 mins to ~8 seconds.
- **Faster CPU**: Switch to `llama3.2:1b` in `rag_chain.py` — 3x faster with slightly lower quality.
- **Keep model warm**: Run `ollama run llama3.2 --keepalive 60m` to avoid reload delays.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `Vector store not found` | Run `python ingest.py` first |
| `Could not load RAG chain` | Make sure `ollama serve` is running |
| `No module named 'langchain_text_splitters'` | Run `pip install langchain-text-splitters` |
| Slow responses (2-3 min) | Check if GPU is being used: `ollama ps` |

---

## Extending This Project

- **Add more document types** — extend `ingest.py` to support `.docx` or `.txt` using LangChain's other document loaders
- **Metadata filtering** — tag chunks by document type and filter retrieval by category
- **Hybrid search** — combine vector search with BM25 keyword search for better precision on policy codes
- **Re-ranking** — add a cross-encoder to re-score retrieved chunks before generation
- **Swap the LLM** — change `LLM_MODEL` to use any model available on Ollama (mistral, gemma2, phi3, etc.)

---

## License

MIT License — feel free to use and adapt for your own document Q&A projects.
