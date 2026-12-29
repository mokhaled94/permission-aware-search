"""Embed the corpus and load it into Qdrant. Vectors are cached in data/."""

import os
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from secure_search.demo import load_corpus
from secure_search.store import Store, batches

docs = load_corpus()
cache = Path("data/vectors.npy")
if not cache.exists() or len(np.load(cache, mmap_mode="r")) != len(docs):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [f"{d['title']}\n{d['abstract']}" for d in docs]
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    np.save(cache, vectors)
vectors = np.load(cache)

client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"), timeout=120)
store = Store(client)
store.create(vectors.shape[1])
for part in batches(docs, 500):
    store.add(docs[part], vectors[part])
time.sleep(2)
while client.get_collection(store.name).status != "green":  # still building the graph
    time.sleep(1)
info = client.get_collection(store.name)
print(f"{info.points_count} documents, {info.indexed_vectors_count} vectors indexed")
