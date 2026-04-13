# 📚 Advanced PDF RAG Chatbot

## 🚀 Project Overview

This project implements a **Retrieval-Augmented Generation (RAG)** based document question-answering system. It allows users to ask natural language questions over a collection of documents (PDF/TXT) and receive accurate, grounded answers along with source citations.

The system retrieves relevant document chunks using vector similarity search and generates responses using a Large Language Model (LLM), ensuring answers are based only on the provided documents.

---

## 🧰 Tech Stack

| Component             | Tool / Library        | Version |
| --------------------- | --------------------- | ------- |
| Programming Language  | Python                | 3.11+   |
| UI                    | Streamlit             | 1.35.0  |
| Embeddings            | Sentence Transformers | 2.7.0   |
| Vector Database       | FAISS (CPU)           | 1.8.0   |
| LLM API               | Groq                  | 0.9.0   |
| PDF Processing        | PyPDF                 | 4.2.0   |
| Numerical Computing   | NumPy                 | 1.26.4  |
| Environment Variables | python-dotenv         | 1.0.1   |
| Deep Learning Backend | PyTorch               | 2.2.2   |

---

## 🏗️ Architecture Overview

The system follows a standard **RAG pipeline**:

```
User Query
   ↓
Query Embedding (Sentence Transformer)
   ↓
FAISS Vector Search (Top-K retrieval)
   ↓
Reranking (CrossEncoder)
   ↓
Context Construction
   ↓
LLM (Groq API)
   ↓
Final Answer + Source Citations
```

### Pipeline Components

1. **Document Ingestion**

   * Load PDF/TXT files
   * Extract text using PyPDF

2. **Chunking**

   * Split documents into overlapping chunks

3. **Embedding**

   * Convert text chunks into vector representations

4. **Vector Storage**

   * Store embeddings in FAISS index

5. **Retrieval**

   * Retrieve top-k relevant chunks

6. **Reranking**

   * Use CrossEncoder to rank chunks by relevance

7. **Answer Generation**

   * Pass retrieved context to LLM to generate grounded answers

---

## ✂️ Chunking Strategy

* Method: Fixed-size word-based chunking
* Chunk size: 500 words
* Overlap: 100 words

### Why this approach?

* Maintains semantic continuity
* Prevents loss of context at chunk boundaries
* Improves retrieval accuracy by ensuring meaningful chunks

---

## 🔎 Embedding Model & Vector Database

### Embedding Model

* Model: `sentence-transformers/all-MiniLM-L6-v2`

### Why this model?

* Lightweight and fast
* Good semantic understanding
* Suitable for small to medium RAG systems

---

### Vector Database

* FAISS (Facebook AI Similarity Search)

### Why FAISS?

* Efficient similarity search
* Fast retrieval
* Easy local persistence

---

## ⚙️ Setup Instructions

### 1. Clone the repository

```
git clone <your-repo-url>
cd RAG
```

### 2. Create virtual environment

```
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Set environment variables

Create a `.env` file:

```
GROQ_API_KEY=your_api_key_here
```

⚠️ Do NOT commit this file.

---

### 5. Run ingestion (IMPORTANT)

```
python ingestion.py
```

This step:

* Loads documents
* Creates chunks
* Generates embeddings
* Stores FAISS index

---

### 6. Run the application

```
streamlit run app.py
```

---

## 🔐 Environment Variables

| Variable     | Description          |
| ------------ | -------------------- |
| GROQ_API_KEY | API key for Groq LLM |

---

## 💬 Example Queries

* What is machine learning?
* What is retrieval augmented generation?
* Explain the RAG pipeline
* What is LangChain?
* What are applications of AI in agriculture?

---

## ❌ Out-of-Scope Query Example

**Question:**
What is blockchain?

**Expected Output:**
I don't know

---

## ⚠️ Known Limitations

1. Document quality directly affects retrieval accuracy
2. Small datasets may cause overlapping retrieval results
3. Only vector-based retrieval (no hybrid search like BM25)
4. No streaming responses (single-shot generation)
5. Chunking is basic and can be improved with semantic methods

---

## 🎯 Key Highlights

* Built RAG pipeline from scratch (no LangChain)
* Implemented FAISS-based vector search
* Added CrossEncoder reranking for better accuracy
* Ensured grounded answers with source attribution
* Proper handling of unknown queries

---

## 🏁 Conclusion

This project demonstrates a complete end-to-end Retrieval-Augmented Generation system that integrates document retrieval with language model generation. It showcases key design decisions such as chunking strategy, embedding selection, and retrieval optimization, making it a strong foundation for building advanced AI-powered document assistants.
