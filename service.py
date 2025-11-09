# service.py
import os, time, uuid, json, glob, logging
from typing import List, Optional, Dict, Tuple

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, Response, RedirectResponse
from pydantic import BaseModel


from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from rag_pipe import RAGIndexer, load_pdf_texts_paths, compose_answer



SERVICE_VERSION = os.getenv("SERVICE_VERSION", "0.1.0")
BUILD_SHA = os.getenv("BUILD_SHA", "")
DATA_DIR = os.getenv("DATA_DIR", "./data")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))

# stricter default for a tiny corpus
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.53"))


HITL_LOG = os.getenv("HITL_LOG", "hitl_queue.jsonl")


INDEX_PATH = os.getenv("INDEX_PATH", "rag_index.faiss")
RECORDS_PATH = os.getenv("RECORDS_PATH", "rag_records.pkl")


#logging
logger = logging.getLogger("rag")
logger.setLevel(logging.INFO)
_sh = logging.StreamHandler()
_sh.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_sh)

def jlog(level: str, **fields):
    fields.setdefault("ts_ms", int(time.time() * 1000))
    msg = json.dumps(fields, ensure_ascii=False)
    getattr(logger, level.lower())(msg)


#metrics
REQS = Counter("requests_total", "HTTP requests", ["endpoint", "method"])
FAILS = Counter("failures_total", "Failures", ["endpoint"])
ASK_LAT = Histogram("ask_latency_seconds", "Latency for /ask")
RETRIEVAL_QUERIES = Counter("retrieval_queries_total", "Retrieval queries", ["k"])
RETRIEVAL_HITS = Counter("retrieval_hits_total", "Retrieval hits", ["k"])


# app
app = FastAPI(title="Boardgame RAG", version=SERVICE_VERSION)

indexer = RAGIndexer(embedding_model_name=EMBED_MODEL)


if os.path.exists(INDEX_PATH) and os.path.exists(RECORDS_PATH):
    try:
        indexer.load(INDEX_PATH, RECORDS_PATH)
        jlog("info", event="index_loaded", stats=indexer.stats())
    except Exception as e:
        jlog("error", event="index_load_fail", error=str(e))



@app.middleware("http")
async def req_id_mw(request: Request, call_next):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.rid = rid
    endpoint = request.url.path
    method = request.method
    REQS.labels(endpoint=endpoint, method=method).inc()
    t0 = time.time()
    try:
        resp = await call_next(request)
        return resp
    finally:
        jlog("info", event="access", endpoint=endpoint, method=method,
             request_id=rid, latency_ms=int((time.time() - t0) * 1000))



class DocItem(BaseModel):
    path: str

class IngestRequest(BaseModel):
    documents: Optional[List[DocItem]] = None  # if None, scan DATA_DIR

class AskFilters(BaseModel):
    filename: Optional[List[str]] = None

class AskRequest(BaseModel):
    query: str
    k: Optional[int] = None
    filters: Optional[AskFilters] = None



def compute_confidence(results: List[Dict], k: int) -> Tuple[float, str]:
    if not results:
        return 0.0, "no results"
    scores = [max(0.0, float(r.get("score", 0.0))) for r in results[:k]]
    top = scores[0] if scores else 0.0
    second = scores[1] if len(scores) > 1 else 0.0
    gap = max(0.0, top - second)
    avg = sum(scores) / max(1, len(scores))
    uniq = len({r["filename"] for r in results[:k]})
    diversity = uniq / max(1, len(scores))
    conf = 0.5 * top + 0.2 * avg + 0.2 * gap + 0.1 * diversity
    conf = float(min(max(conf, 0.0), 1.0))
    expl = f"top={top:.2f}, gap={gap:.2f}, avg={avg:.2f}, diversity={diversity:.2f}"
    return conf, expl

def enqueue_hitl(record: Dict):
    try:
        with open(HITL_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        jlog("error", event="hitl_log_fail", error=str(e))


#endpoints
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")

@app.get("/health")
def health():
    return {"status": "ok", "version": SERVICE_VERSION, "build_sha": BUILD_SHA or None}

@app.post("/ingest")
def ingest(req: IngestRequest, request: Request):
    rid = request.state.rid
    try:
        # Collect PDF paths
        if req.documents:
            paths: List[str] = []
            for d in req.documents:
                p = d.path
                if os.path.isdir(p):
                    paths += sorted(glob.glob(os.path.join(p, "*.pdf")))
                elif os.path.isfile(p) and p.lower().endswith(".pdf"):
                    paths.append(p)
        else:
            os.makedirs(DATA_DIR, exist_ok=True)
            paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))

        docs = load_pdf_texts_paths(paths)
        if indexer.stats().get("records", 0) == 0:
            indexer.build_index(docs)
        else:
            indexer.add_docs(docs)

        
        try:
            indexer.save(INDEX_PATH, RECORDS_PATH)
        except Exception as e:
            jlog("error", event="index_save_fail", error=str(e))

        ingested = len({os.path.basename(p) for p in paths})
        chunks = len(docs)
        jlog("info", event="ingest_ok", request_id=rid, files=ingested, chunks=chunks)
        return {"ingested": ingested, "chunks": chunks, "index_stats": indexer.stats()}
    except Exception as e:
        FAILS.labels(endpoint="/ingest").inc()
        jlog("error", event="ingest_fail", request_id=rid, error=str(e))
        raise HTTPException(500, str(e))

@app.post("/ask")
def ask(req: AskRequest, request: Request):
    rid = request.state.rid
    t0 = time.time()
    try:
        k = req.k or DEFAULT_TOP_K
        filename_filter = None
        if req.filters and req.filters.filename:
            filename_filter = req.filters.filename

        results = indexer.search(req.query, top_k=k, filename_filter=filename_filter)
        answer = compose_answer(req.query, results)

        # metrics
        RETRIEVAL_QUERIES.labels(k=str(k)).inc()
        if results:
            RETRIEVAL_HITS.labels(k=str(k)).inc()

        confidence, explanation = compute_confidence(results, k)
        review_required = confidence < CONFIDENCE_THRESHOLD
        latency_ms = int((time.time() - t0) * 1000)
        ASK_LAT.observe((time.time() - t0))

        resp = {
            "answer": answer,
            "contexts": [
                {"text": r["text"], "filename": r["filename"], "page": r["page"], "score": r.get("score", 0.0)}
                for r in results
            ],
            "latency_ms": latency_ms,
            "confidence": round(confidence, 3),
            "review_required": review_required,
        }

        if review_required:
            review_id = str(uuid.uuid4())
            preview = [
                {
                    "filename": r["filename"],
                    "page": r["page"],
                    "score": round(float(r.get("score", 0.0)), 3),
                    "text_preview": r["text"][:200]
                }
                for r in results
            ]
            enqueue_hitl({
                "review_id": review_id,
                "ts_ms": int(time.time() * 1000),
                "request_id": rid,
                "query": req.query,
                "k": k,
                "confidence": confidence,
                "threshold": CONFIDENCE_THRESHOLD,
                "explanation": explanation,
                "contexts": preview
            })
            resp["explanation"] = explanation
            resp["review_id"] = review_id
            resp["escalation_note"] = {
                "reason": "low confidence",
                "request_id": rid,
                "review_id": review_id,
                "queue_file": HITL_LOG
            }

        return JSONResponse(resp)

    except Exception as e:
        FAILS.labels(endpoint="/ask").inc()
        jlog("error", event="ask_fail", request_id=rid, error=str(e))
        raise HTTPException(500, str(e))

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
