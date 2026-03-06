import chromadb
import re

from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder


model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


client = chromadb.PersistentClient(path="vector_db")

try:
    collection = client.get_collection("cyber_report")
except:
    collection = client.create_collection("cyber_report")


def vector_search(query, k=8):

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    docs = []

    for i in range(len(results["documents"][0])):

        docs.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i]
        })

    return docs


def keyword_search(query):

    all_docs = collection.get()

    matches = []

    query_words = query.lower().split()

    for doc, meta in zip(all_docs["documents"], all_docs["metadatas"]):

        text = doc.lower()

        match_count = sum(word in text for word in query_words)

        if match_count >= 2:

            matches.append({
                "text": doc,
                "metadata": meta
            })

    return matches[:8]


NUM_RE = re.compile(r"\b\d{3,}\b")


def score_doc_text(text):

    t = text.lower()

    score = 0

    if "we estimate that there are" in t:
        score += 8

    if "cyber security professionals" in t:
        score += 6

    if "jobs" in t or "employment" in t:
        score += 4

    if NUM_RE.search(t):
        score += 2

    return score


def hybrid_search(query, k=5):

    vector_results = vector_search(query, k=10)

    keyword_results = keyword_search(query)

    combined = {r["text"]: r for r in (vector_results + keyword_results)}.values()

    # heuristic scoring
    scored = []

    for r in combined:

        s = score_doc_text(r["text"])

        scored.append((s, r))

    scored.sort(key=lambda x: x[0], reverse=True)

    candidates = [r for _, r in scored[:10]]

    # cross-encoder reranking
    pairs = [(query, r["text"]) for r in candidates]

    rerank_scores = reranker.predict(pairs)

    ranked = sorted(
        zip(rerank_scores, candidates),
        key=lambda x: x[0],
        reverse=True
    )

    return [r for _, r in ranked[:k]]