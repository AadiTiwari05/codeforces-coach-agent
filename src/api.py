from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.agent.loop import run_agent
from src.tools.coach_tools import get_retriever

app = FastAPI(title="Codeforces Coach Agent API")


class RetrieveRequest(BaseModel):
    query: str
    k: int = 5
    min_rating: int | None = None
    max_rating: int | None = None
    tags: list[str] | None = None
    use_hybrid: bool = True
    use_reranker: bool = True


class CoachRequest(BaseModel):
    message: str
    history: list[dict] | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    retriever = get_retriever()
    hits = retriever.retrieve(
        query=req.query,
        k=req.k,
        min_rating=req.min_rating,
        max_rating=req.max_rating,
        tags=req.tags,
        use_hybrid=req.use_hybrid,
        use_reranker=req.use_reranker,
    )
    return {"results": hits}


@app.post("/coach")
def coach(req: CoachRequest):
    try:
        return run_agent(user_message=req.message, history=req.history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))