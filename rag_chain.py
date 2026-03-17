"""
rag_chain.py — Builds the RAG chain using LCEL (LangChain Expression Language).
Compatible with langchain >= 0.2. No deprecated RetrievalQA needed.
"""

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
TOP_K = 4

SYSTEM_PROMPT = """You are a helpful and accurate bank policy assistant.
Your job is to answer customer and staff questions strictly based on the bank's official policy documents provided below.

Rules you must follow:
- Answer ONLY from the context provided. Do not use outside knowledge.
- If the answer is not in the context, respond with: "I'm sorry, I don't have information on that in our current policy documents. Please contact the bank directly for assistance."
- Be concise and clear. Use bullet points for multi-part answers.
- Always mention the source document name when possible.
- Never make up fees, percentages, or dates.

Context from policy documents:
{context}

Question: {question}

Answer:"""


def load_vectorstore():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="bank_policies"
    )
    return vectorstore


def format_docs(docs):
    """Concatenate retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain():
    """Build and return the RAG chain using LCEL."""
    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )

    prompt = PromptTemplate(
        template=SYSTEM_PROMPT,
        input_variables=["context", "question"]
    )

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
        num_predict=512,
    )

    # LCEL chain — retrieves docs, formats them, runs through LLM
    rag_chain = (
        RunnableParallel({
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "source_documents": retriever,
        })
        | RunnableParallel({
            "result": (
                RunnablePassthrough()
                | (lambda x: prompt.format(context=x["context"], question=x["question"]))
                | llm
                | StrOutputParser()
            ),
            "source_documents": lambda x: x["source_documents"],
        })
    )

    return rag_chain


def format_sources(source_docs) -> str:
    """Format source document citations for display."""
    seen = set()
    sources = []
    for doc in source_docs:
        src = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        key = f"{src}::{page}"
        if key not in seen:
            seen.add(key)
            filename = src.split("/")[-1]
            try:
                sources.append(f"📄 **{filename}** — page {int(page) + 1}")
            except (ValueError, TypeError):
                sources.append(f"📄 **{filename}**")
    return "\n".join(sources) if sources else ""