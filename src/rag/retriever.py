import pickle
import re
from pathlib import Path

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

CHROMA_DIR = Path("data/chroma_db")
BM25_PATH = Path("data/bm25.pkl")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class ProblemRetriever:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_collection("cf_problems")

        with BM25_PATH.open("rb") as f:
            bm25_data = pickle.load(f)
        self.bm25 = bm25_data["bm25"]
        self.bm25_ids = bm25_data["ids"]
        self.bm25_docs = bm25_data["docs"]
        self.bm25_metas = bm25_data["metadatas"]
        self.id_to_idx = {cid: i for i, cid in enumerate(self.bm25_ids)}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    @staticmethod
    def _matches_filters(
        meta: dict,
        section: str | None,
        min_rating: int | None,
        max_rating: int | None,
        tags: list[str] | None,
    ) -> bool:
        if section and meta.get("section") != section:
            return False
        rating = meta.get("rating", 0)
        if min_rating is not None and rating < min_rating:
            return False
        if max_rating is not None and rating > max_rating:
            return False
        if tags:
            prob_tags = set(meta.get("tags", "").split(","))
            if not any(t in prob_tags for t in tags):
                return False
        return True

    def _vector_search(
        self,
        query: str,
        top_n: int,
        section: str,
        min_rating: int | None,
        max_rating: int | None,
        tags: list[str] | None,
    ) -> list[str]:
        clauses = [{"section": {"$eq": section}}]
        if min_rating is not None:
            clauses.append({"rating": {"$gte": min_rating}})
        if max_rating is not None:
            clauses.append({"rating": {"$lte": max_rating}})
        where = clauses[0] if len(clauses) == 1 else {"$and": clauses}

        q_emb = self.embedder.encode(
            f"Represent this sentence for searching relevant passages: {query}",
            normalize_embeddings=True,
        ).tolist()

        # Fetch extra candidates if tag post-filtering is needed
        fetch_n = top_n * 3 if tags else top_n
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=fetch_n,
            where=where,
        )
        ids = res["ids"][0]
        metas = res["metadatas"][0]
        if tags:
            ids = [
                cid
                for cid, m in zip(ids, metas)
                if self._matches_filters(m, section, min_rating, max_rating, tags)
            ]
        return ids[:top_n]

    def _bm25_search(
        self,
        query: str,
        top_n: int,
        section: str,
        min_rating: int | None,
        max_rating: int | None,
        tags: list[str] | None,
    ) -> list[str]:
        scores = self.bm25.get_scores(self._tokenize(query))
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )
        results = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                break
            if self._matches_filters(
                self.bm25_metas[idx], section, min_rating, max_rating, tags
            ):
                results.append(self.bm25_ids[idx])
                if len(results) >= top_n:
                    break
        return results

    def retrieve(
        self,
        query: str,
        k: int = 5,
        section: str = "statement",
        min_rating: int | None = None,
        max_rating: int | None = None,
        tags: list[str] | None = None,
        use_hybrid: bool = True,
        use_reranker: bool = True,
    ) -> list[dict]:
        candidate_n = 20
        vec_ids = self._vector_search(
            query, candidate_n, section, min_rating, max_rating, tags
        )

        if use_hybrid:
            bm25_ids = self._bm25_search(
                query, candidate_n, section, min_rating, max_rating, tags
            )
            # Reciprocal Rank Fusion (RRF)
            rrf_scores: dict[str, float] = {}
            for rank, cid in enumerate(vec_ids):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank + 1)
            for rank, cid in enumerate(bm25_ids):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank + 1)
            candidate_ids = sorted(
                rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True
            )[:candidate_n]
        else:
            candidate_ids = vec_ids[:candidate_n]

        if not candidate_ids:
            return []

        if use_reranker:
            pairs = [(query, self.bm25_docs[self.id_to_idx[cid]]) for cid in candidate_ids]
            rerank_scores = self.reranker.predict(pairs)
            scored = sorted(
                zip(candidate_ids, rerank_scores), key=lambda x: x[1], reverse=True
            )
            final_ids = [cid for cid, _ in scored[:k]]
            scores_out = [float(s) for _, s in scored[:k]]
        else:
            final_ids = candidate_ids[:k]
            scores_out = [1.0 / (i + 1) for i in range(len(final_ids))]

        results = []
        for cid, score in zip(final_ids, scores_out):
            idx = self.id_to_idx[cid]
            meta = self.bm25_metas[idx]
            results.append(
                {
                    "chunk_id": cid,
                    "score": round(score, 4),
                    "problem_id": meta["problem_id"],
                    "name": meta["name"],
                    "rating": meta["rating"],
                    "tags": meta["tags"].split(",") if meta["tags"] else [],
                    "url": meta["url"],
                    "editorial_url": meta["editorial_url"],
                    "text": self.bm25_docs[idx],
                }
            )
        return results

    def get_chunk(self, problem_id: str, section: str) -> dict | None:
        cid = f"{problem_id}_{section}"
        idx = self.id_to_idx.get(cid)
        if idx is None:
            return None
        meta = self.bm25_metas[idx]
        return {
            "chunk_id": cid,
            "problem_id": meta["problem_id"],
            "name": meta["name"],
            "rating": meta["rating"],
            "tags": meta["tags"].split(",") if meta["tags"] else [],
            "url": meta["url"],
            "editorial_url": meta["editorial_url"],
            "section": section,
            "text": self.bm25_docs[idx],
        }