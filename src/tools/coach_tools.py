from src.rag.retriever import ProblemRetriever

# Lazy singleton so models load once
_retriever: ProblemRetriever | None = None


def get_retriever() -> ProblemRetriever:
    global _retriever
    if _retriever is None:
        _retriever = ProblemRetriever()
    return _retriever


def search_problems(
    query: str,
    min_rating: int | None = None,
    max_rating: int | None = None,
    tags: list[str] | None = None,
) -> list[dict]:
    """Search indexed Codeforces problems using hybrid retrieval + reranking."""
    retriever = get_retriever()
    hits = retriever.retrieve(
        query=query,
        k=5,
        section="statement",
        min_rating=min_rating,
        max_rating=max_rating,
        tags=tags,
    )
    return [
        {
            "problem_id": h["problem_id"],
            "name": h["name"],
            "rating": h["rating"],
            "tags": h["tags"],
            "url": h["url"],
            "score": h["score"],
            "statement_preview": h["text"][:450],
        }
        for h in hits
    ]


def get_hint(problem_id: str, level: int = 1) -> dict:
    """Retrieve level-gated context and citation for a problem."""
    if level not in (1, 2, 3):
        return {"error": "level must be 1 (nudge), 2 (approach), or 3 (full solution)."}

    retriever = get_retriever()
    section_map = {1: "statement", 2: "idea", 3: "solution"}
    section = section_map[level]

    chunk = retriever.get_chunk(problem_id.strip(), section)
    if chunk is None:
        return {"error": f"Problem '{problem_id}' not found in local index."}

    rules = {
        1: "LEVEL 1 (NUDGE): Ask a guiding question or point to a key constraint/invariant. DO NOT name the full algorithm or reveal the solution.",
        2: "LEVEL 2 (APPROACH): Explain the core idea and data structure/algorithm, but DO NOT write code or full implementation steps.",
        3: "LEVEL 3 (FULL SOLUTION): Provide the complete walkthrough, complexity, and implementation details.",
    }

    return {
        "problem_id": chunk["problem_id"],
        "name": chunk["name"],
        "rating": chunk["rating"],
        "tags": chunk["tags"],
        "level": level,
        "instruction": rules[level],
        "context": chunk["text"],
        "citation": {
            "chunk_id": chunk["chunk_id"],
            "problem_id": chunk["problem_id"],
            "section": section,
            "editorial_url": chunk["editorial_url"],
            "problem_url": chunk["url"],
        },
    }