import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from src import config
from src.rag import RAG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rag-api")

STATIC = Path(__file__).parent / "static"
rag = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag
    rag = RAG()                      # loaded ONCE at startup
    log.info("RAG ready: %d chunks", len(rag.retriever.chunks))
    yield


def client_ip(request: Request) -> str:
    # On Cloud Run the real user IP is in X-Forwarded-For
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


limiter = Limiter(key_func=client_ip)
app = FastAPI(title="Sherlock Holmes RAG", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

daily = {"day": date.today(), "count": 0}


def check_daily_cap():
    today = date.today()
    if daily["day"] != today:
        daily.update(day=today, count=0)
    if daily["count"] >= config.DAILY_CAP:
        raise HTTPException(status_code=429, detail="Daily limit reached. Try again tomorrow.")
    daily["count"] += 1


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class Source(BaseModel):
    chunk_id: int
    text: str


class Retrieved(BaseModel):
    chunk_id: int
    score: float


class Answer(BaseModel):
    answer: str
    sources: list[Source]        # only the cited chunks, with text
    retrieved: list[Retrieved]   # everything retrieved, ids + scores (for debugging)
    latency_ms: int
    model: str


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "ready": rag is not None}


@app.post("/ask", response_model=Answer)
@limiter.limit(config.RATE_LIMIT)
def ask(request: Request, q: Question):
    check_daily_cap()
    start = time.perf_counter()
    try:
        answer, hits = rag.ask(q.question)
    except Exception:
        log.exception("ask failed")
        raise HTTPException(status_code=502, detail="Could not get an answer. Try again.")

    cited = {int(n) for n in re.findall(r"\[Chunk (\d+)\]", answer)}
    chunks = rag.retriever.chunks
    sources = [Source(chunk_id=i, text=chunks[i]) for i in sorted(cited) if i < len(chunks)]
    retrieved = [Retrieved(chunk_id=i, score=round(s, 3)) for i, s in hits]
    latency = int((time.perf_counter() - start) * 1000)
    log.info("q=%r retrieved=%s cited=%s latency=%dms",
             q.question, [i for i, _ in hits], sorted(cited), latency)

    return Answer(answer=answer, sources=sources, retrieved=retrieved,
                  latency_ms=latency, model=config.LLM_MODEL)