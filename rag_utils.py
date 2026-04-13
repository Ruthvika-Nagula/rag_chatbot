import pickle
import faiss
import numpy as np
import os

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder

from config import *
from prompts import *

import streamlit as st

load_dotenv()

# API
api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")
client = Groq(api_key=api_key)

# Load index
if not os.path.exists(INDEX_FILE) or not os.path.exists(CHUNKS_FILE):
    raise Exception("❌ Run ingestion.py first")

index = faiss.read_index(INDEX_FILE)

with open(CHUNKS_FILE, "rb") as f:
    chunks = pickle.load(f)

# Models
embedder = SentenceTransformer(EMBEDDING_MODEL)
reranker = CrossEncoder("BAAI/bge-reranker-base")

# Config
RETRIEVAL_K = 20
FINAL_K = 5
RELEVANCE_THRESHOLD = 0.35
SOURCE_THRESHOLD = 0.5


# ---------------- LLM ---------------- #
def call_llm(prompt):
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM Error: {str(e)}"


# ---------------- RETRIEVE ---------------- #
def retrieve(query):
    query_vec = embedder.encode([query])
    D, I = index.search(np.array(query_vec).astype("float32"), RETRIEVAL_K)

    results = []

    for dist, idx in zip(D[0], I[0]):
        if idx < len(chunks):
            results.append({
                **chunks[idx],
                "distance": float(dist)
            })

    return results


# ---------------- DEDUP ---------------- #
def deduplicate(results):
    seen = set()
    unique = []

    for r in results:
        key = (r["text"], r["source"], r["page"])
        if key not in seen:
            seen.add(key)
            unique.append(r)

    return unique


# ---------------- RERANK ---------------- #
def rerank(query, docs):
    pairs = [[query, d["text"]] for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    top_docs = [r[0] for r in ranked[:FINAL_K]]
    top_scores = [r[1] for r in ranked[:FINAL_K]]

    return top_docs, top_scores


# ---------------- CONTEXT ---------------- #
def build_context(chunks):
    context = ""
    for c in chunks:
        context += f"\nSource: {c['source']} | Page {c['page']}\n{c['text']}\n"
    return context


# ---------------- SOURCES ---------------- #
def format_sources(chunks):
    source_map = {}

    for c in chunks:
        if c["source"] not in source_map:
            source_map[c["source"]] = set()

        source_map[c["source"]].add(c["page"])

    return [
        f"{src} (Pages: {', '.join(map(str, sorted(pages)))})"
        for src, pages in source_map.items()
    ]


# ---------------- MAIN ---------------- #
def answer_question(query):

    retrieved = retrieve(query)
    retrieved = deduplicate(retrieved)

    if not retrieved:
        return {"answer": "I don't know", "sources": [], "raw_chunks": [], "found": False}

    final_chunks, scores = rerank(query, retrieved)

    if max(scores) < RELEVANCE_THRESHOLD:
        return {"answer": "I don't know", "sources": [], "raw_chunks": [], "found": False}

    # 🔥 Filter sources
    filtered_chunks = [c for c, s in zip(final_chunks, scores) if s >= SOURCE_THRESHOLD]

    if not filtered_chunks:
        filtered_chunks = [final_chunks[0]]

    context = build_context(filtered_chunks)

    prompt = f"""
{SYSTEM_PROMPT}

Answer strictly based on the context below.
If not found, say "I don't know".

Context:
{context}

Question:
{query}

Answer:
"""

    answer = call_llm(prompt)

    if "don't know" in answer.lower():
        return {"answer": "I don't know", "sources": [], "raw_chunks": [], "found": False}

    return {
        "answer": answer,
        "sources": format_sources(filtered_chunks),
        "raw_chunks": filtered_chunks,
        "found": True
    }