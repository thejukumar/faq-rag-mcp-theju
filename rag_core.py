import os
import json
from typing import Dict, List, Tuple
from pathlib import Path

import numpy as np
from tqdm import tqdm
from openai import OpenAI

# --- Config ---
FAQ_DIR = os.getenv("FAQ_DIR", str(Path(__file__).parent / "faqs"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-ada-002")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "4"))

# Initialize the OpenAI client (fail fast if key missing)
_API_KEY = os.getenv("OPENAI_API_KEY")
if not _API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set")
client = OpenAI(api_key=_API_KEY)

# Globals (preloaded at import)
_CHUNKS: List[str] = []
_SOURCES: List[str] = []
_CHUNK_EMBEDS: np.ndarray | None = None  # shape: (N, d)

# ---------------- Core utilities ----------------
def _chunk_text(text: str, size: int = CHUNK_SIZE) -> List[str]:
    """Split text into fixed-size chunks and return the list of chunks."""
    if not text or not text.strip():
        return []
    
    words = text.split()
    if not words:
        return []
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        word_length = len(word)
        needed_length = word_length + (1 if current_chunk else 0)
        
        if current_length + needed_length > size and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [word]
            current_length = word_length
        else:
            current_chunk.append(word)
            current_length += needed_length
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def _load_and_chunk_faqs(faq_dir: str) -> Tuple[List[str], List[str]]:
    """Load *.md files, chunk each, and return (chunks, matching_source_filenames)."""
    all_chunks = []
    all_sources = []
    
    faq_path = Path(faq_dir)
    if not faq_path.exists():
        raise FileNotFoundError(f"FAQ directory not found: {faq_dir}")
    
    md_files = sorted(faq_path.glob("*.md"))
    if not md_files:
        raise ValueError(f"No .md files found in {faq_dir}")
    
    for md_file in md_files:
        content = md_file.read_text(encoding="utf-8")
        chunks = _chunk_text(content, CHUNK_SIZE)
        
        for chunk in chunks:
            all_chunks.append(chunk)
            all_sources.append(md_file.name)
    
    return all_chunks, all_sources

def _embed_texts(texts: List[str]) -> np.ndarray:
    """Create embeddings for texts and return a (N, d) float32 numpy array."""
    if not texts:
        return np.array([], dtype=np.float32).reshape(0, 1536)
    
    response = client.embeddings.create(
        input=texts,
        model=EMBED_MODEL
    )
    
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings, dtype=np.float32)

def _embed_query(q: str) -> np.ndarray:
    """Create an embedding for the query and return a (d,) float32 vector."""
    response = client.embeddings.create(
        input=[q],
        model=EMBED_MODEL
    )
    
    embedding = np.array(response.data[0].embedding, dtype=np.float32)
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

def _generate_answer(context: str, question: str) -> str:
    """Call the chat model to answer using only context and cite filenames."""
    system_prompt = (
        "You are a helpful assistant. Answer questions using ONLY the provided context. "
        "You MUST cite at least 2 different source files in your answer using the format "
        "(Source: filename.md). If the context doesn't contain enough information, say so."
    )
    
    user_prompt = f"""Context:
{context}

Question: {question}

Answer:"""
    
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7
    )
    
    return response.choices[0].message.content

# ---------------- Public API ----------------
def ask_faq_core(question: str, top_k: int = TOP_K_DEFAULT) -> Dict[str, object]:
    q = (question or "").strip()
    if not q:
        raise ValueError("question is required")
    if top_k <= 0:
        top_k = TOP_K_DEFAULT

    # If not yet implemented, return a safe placeholder so wrappers run.
    if _CHUNK_EMBEDS is None or len(_CHUNKS) == 0:
        return {
            "answer": "Placeholder: implement retrieval + grounded generation with citations.",
            "sources": ["faq_auth.md", "faq_employee.md"],
        }

    q_emb = _embed_query(q)

    sims = _CHUNK_EMBEDS @ q_emb  # cosine if rows are normalized
    top_idx = np.argsort(sims)[-top_k:][::-1]
    top_files = [_SOURCES[i] for i in top_idx]
    context_parts = [f"From {_SOURCES[i]}:\n{_CHUNKS[i]}" for i in top_idx]
    context = "\n\n".join(context_parts)

    answer = _generate_answer(context, q)
    distinct_sources = sorted(list({f for f in top_files}))
    sources_out = distinct_sources[:2] if len(distinct_sources) >= 2 else distinct_sources
    return {"answer": answer, "sources": sources_out}

# ---------------- Module preload ----------------
def _preload() -> None:
    """Load and chunk FAQs, compute embeddings, L2-normalize rows, assign globals."""
    global _CHUNKS, _SOURCES, _CHUNK_EMBEDS
    
    print("Loading and chunking FAQs...")
    _CHUNKS, _SOURCES = _load_and_chunk_faqs(FAQ_DIR)
    print(f"Loaded {len(_CHUNKS)} chunks from {len(set(_SOURCES))} files")
    
    print("Creating embeddings...")
    _CHUNK_EMBEDS = _embed_texts(_CHUNKS)
    
    print("Normalizing embeddings...")
    norms = np.linalg.norm(_CHUNK_EMBEDS, axis=1, keepdims=True)
    _CHUNK_EMBEDS = _CHUNK_EMBEDS / norms
    
    print("RAG system ready!")

# Run preload at import time (enable after implementation)
_preload()

# ---------------- Optional CLI runner ----------------
def main_cli():
    q = input("Enter your question: ")
    print(json.dumps(ask_faq_core(q), indent=2))

if __name__ == "__main__":
    main_cli()
