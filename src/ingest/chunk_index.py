import json
import pickle
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

RAW_PATH = Path("data/raw/problems.jsonl")
CHROMA_DIR = Path("data/chroma_db")
BM25_PATH = Path("data/bm25.pkl")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def split_editorial(editorial: str) -> tuple[str, str]:
    """Split editorial into (idea, full_solution) without leaking code into idea."""
    # Cut before code fences or explicit Implementation/Code headers
    split_match = re.search(
        r"(```|\n\s*(?:#+\s*)?(?:implementation|code|c\+\+|python)\s*:?\s*\n)",
        editorial,
        flags=re.IGNORECASE,
    )
    if split_match and split_match.start() > 40:
        idea = editorial[: split_match.start()].strip()
    else:
        # Fallback: first half of paragraphs (at least 1)
        paras = [p.strip() for p in editorial.split("\n\n") if p.strip()]
        half = max(1, len(paras) // 2)
        idea = "\n\n".join(paras[:half])

    return idea, editorial.strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def main():
    print(f"Loading embedding model: {EMBED_MODEL}...")
    embedder = SentenceTransformer(EMBED_MODEL)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name="cf_problems",
        metadata={"hnsw:space": "cosine"},
    )

    ids, docs, metadatas = [], [], []

    with RAW_PATH.open(encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            idea, solution = split_editorial(p["editorial"])
            sections = {
                "statement": p["statement"].strip(),
                "idea": idea,
                "solution": solution,
            }
            base_meta = {
                "problem_id": p["problem_id"],
                "name": p["name"],
                "rating": int(p["rating"]),
                "tags": ",".join(p.get("tags", [])),
                "url": p["url"],
                "editorial_url": p["editorial_url"],
            }
            for section, text in sections.items():
                if not text:
                    continue
                ids.append(f"{p['problem_id']}_{section}")
                docs.append(text)
                metadatas.append({**base_meta, "section": section})

    print(f"Embedding {len(docs)} chunks (this takes ~1-2 min on CPU)...")
    embeddings = embedder.encode(
        docs, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    ).tolist()

    # Upsert into Chroma in batches
    batch_size = 250
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            documents=docs[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    print("Building BM25 index...")
    tokenized_corpus = [tokenize(d) for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    with BM25_PATH.open("wb") as f:
        pickle.dump(
            {"bm25": bm25, "ids": ids, "docs": docs, "metadatas": metadatas}, f
        )

    print(
        f"Done! Indexed {collection.count()} chunks in Chroma and saved BM25 to {BM25_PATH}"
    )


if __name__ == "__main__":
    main()