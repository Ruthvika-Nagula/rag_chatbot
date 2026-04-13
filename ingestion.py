import os
import pickle
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from config import *

os.makedirs(VECTORSTORE_FOLDER, exist_ok=True)

# ✅ Embedding model
model = SentenceTransformer(EMBEDDING_MODEL)


# ---------------- CLEAN TEXT ---------------- #
def clean_text(text):
    return text.replace("\n", " ").strip()


# ---------------- CHUNKING ---------------- #
def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])

        # Ignore very small chunks
        if len(chunk.split()) > 30:
            chunks.append(chunk)

    return chunks


documents = []

# ---------------- LOAD FILES ---------------- #
for file in os.listdir(DOCS_FOLDER):

    if file.endswith(".pdf"):

        reader = PdfReader(os.path.join(DOCS_FOLDER, file))

        for page_num, page in enumerate(reader.pages):

            text = page.extract_text()

            if text:
                text = clean_text(text)
                chunks = chunk_text(text)

                for c in chunks:
                    documents.append({
                        "text": c,
                        "source": file,
                        "page": page_num + 1
                    })

print(f"✅ Total chunks: {len(documents)}")

# ---------------- EMBEDDINGS ---------------- #
texts = [d["text"] for d in documents]

embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

# ---------------- FAISS ---------------- #
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# ---------------- SAVE ---------------- #
faiss.write_index(index, INDEX_FILE)

with open(CHUNKS_FILE, "wb") as f:
    pickle.dump(documents, f)

print("✅ Vectorstore created successfully!")