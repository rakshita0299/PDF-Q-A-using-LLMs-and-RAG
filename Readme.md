# Boardgame RAG (Retrieval-Augmented Q&A)

Small FastAPI service that answers questions from **boardgame rulebook PDFs** using:

* **pdfplumber** → extract text from PDFs
* **chunking** → sentence-aware packing with overlap
* **SentenceTransformers (MiniLM)** → embeddings
* **FAISS** (inner product over normalized vectors) → retrieval
* **FastAPI** → `/ingest`, `/ask`, `/health`, `/metrics`
* **Prometheus** → basic counters/histograms
* **HITL queue** → optional low-confidence review as JSONL



## Repo layout

```
.
├─ service.py          # FastAPI app: endpoints, metrics
├─ rag_pipe.py         # ingestion, cleaning, chunking
├─ eval.py             # simple recall/similarity evaluator
├─ overfit_check.py    # LODO overfitting check
├─ evalset.jsonl       # sample 
├─ requirements.txt   
├─ Dockerfile          
├─ docker-compose.yml  
├─ .dockerignore
└─ app/
   └─ .data/           #  PDFs here 
```

## How the code works (quick tour)

### `rag_pipe.py`

* `clean_text(text)` → removes page headers, non-ASCII, collapses whitespace.
* `_chunk_text(text, chunk_size=400, overlap=150)` → splits on punctuation, packs by **word budget** with overlap.
* `load_pdf_texts_paths(paths, ...)` → reads PDFs with `pdfplumber`, extracts per-page text, cleans, chunks; returns `[{text, metadata}]`.
* **`RAGIndexer`**

  * `__init__(embedding_model_name)` → loads SentenceTransformer.
  * `_encode(texts)` → normalized float32 vectors.
  * `build_index(docs)` / `add_docs(docs)` → create/extend a **`faiss.IndexFlatIP`** with vectors; store parallel `records`.
  * `search(query, top_k, filename_filter)` → encode query, FAISS search, apply optional filename allow-list, return results with scores.
  * `save(index_path, records_path)` / `load(...)` → persist/reload FAISS and records with pickle.
  * `stats()` → small summary (vectors, files).
* `compose_answer(query, retrieved_chunks)` → concatenates top chunks with inline citations.

### `service.py`

* **ENV config**: `SERVICE_VERSION`, `DATA_DIR`, `EMBED_MODEL`, `TOP_K`, `CONFIDENCE_THRESHOLD`, `INDEX_PATH`, `RECORDS_PATH`, `HITL_LOG`.
* **Logging**: compact JSON lines (`jlog`).
* **Prometheus metrics**: `requests_total`, `failures_total`, `/ask` latency histogram, retrieval counters.
* **App state**: creates a single `RAGIndexer`. On startup, tries to `load()` index/records if paths exist.
* **Endpoints**

  * `GET /health` → `{status, version, build_sha}`
  * `POST /ingest` → scans `DATA_DIR` (or explicit list), builds/adds to index, persists, returns counts + `index_stats`.
  * `POST /ask` → body:

    ```json
    { "query": "text", "k": 5, "filters": { "filename": ["codenames.pdf"] } }
    ```

    returns `{answer, contexts[], latency_ms, confidence, review_required, ...}`
    Confidence = mix of top score, average, margin, diversity.
  * `GET /metrics` → Prometheus text format.
* **HITL**: when `confidence < CONFIDENCE_THRESHOLD`, writes a small item to `HITL_LOG` (`.jsonl`).

## Progress & results log (what changed and why it helped)
1) Chunking upgrade: characters → sentences (word budgets)

We replaced character-slicing with sentence-aware packing. chunk_size/overlap now mean words, not characters (e.g., 400/150 ≈ 400-word chunks with 150-word overlap). This keeps rule text intact, improves semantic matching, and reduces vague partial fragments—especially helpful for lists and structured instructions. 

2) Evaluation alignment: fix filename mismatches

Early recall looked “broken” because eval labels used names like monopoly_handbook.pdf while the index had monopoly.pdf. We added a canonicalization step (lowercase, strip extension/separators, and drop suffixes like rules|rulebook|handbook|manual|guide|instructions) so both sides refer to the same logical document (“monopoly”). After alignment, a small 5-question test hit Recall@5 = 1.0—the metric now reflects reality instead of filename quirks. 

Snapshot run: n=5 | Recall@5=0.80 | AvgAnswerSim=0.36 | AvgLatency=39ms. After adding more diverse questions, AvgAnswerSim nudged up to 0.41—pointing to chunking/document coverage as the next lever. 

3) Overfitting sanity check (LODO)

A quick Leave-One-Document-Out pass suggests MEDIUM overfitting risk:
Base Recall@5=0.80 | BaseSim=0.36 | LODO Sim=0.11 | Drop=0.25 (n=5; base vs. target-held-out).
Actionably: expand the corpus, diversify eval questions, and consider a small MMR-style re-ranking to avoid same-file clustering. 

4) Confidence & HITL (example)

One representative /ask response produced confidence = 0.411, below the default gate 0.60 → flagged for review. Why?
top=0.56 (moderate best hit), gap=0.07 (1st≈2nd → unstable rank), avg=0.48 (rest are middling), diversity=0.20 (most hits from one file).
Quick wins: tighten the query phrasing to use the rulebook’s wording, filter by known filename when possible, add/clean documents (and OCR if needed), or tweak the threshold (0.55 for fewer false alarms; 0.65 for stricter). 

Here’s a drop-in replacement for your **How to run** 

## Prerequisites

## If you already have the Docker image

### Run with `docker run` (bind mounts)

**Windows PowerShell**

```powershell
# create a folder to persist the FAISS index and HITL log
if (!(Test-Path .\store)) { New-Item -ItemType Directory -Path .\store | Out-Null }

docker run --rm -d -p 8000:8000 `
  -v "${PWD}\app\.data:/app/data:ro" `
  -v "${PWD}\store:/app/store" `
  --name boardgame_rag `
  boardgame-rag:cpu
```

**macOS/Linux**

```bash
mkdir -p store
docker run --rm -d -p 8000:8000 \
  -v "$PWD/app/.data:/app/data:ro" \
  -v "$PWD/store:/app/store" \
  --name boardgame_rag \
  boardgame-rag:cpu
```

### Or run with Docker Compose (named volumes)

```bash
docker compose up --build -d
```

This maps **8000 → 8000**, mounts `./app/.data` read-only, and persists index/logs in the named volume `rag_store`.

## Health check, ingest, and ask

**PowerShell**

```powershell
# health
Invoke-RestMethod "http://localhost:8000/health"

# ingest (reads mounted /app/data)
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/ingest" `
  -ContentType "application/json" -Body "{}"

# ask
$body = @{ query = "How many players can play Codenames?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/ask" `
  -ContentType "application/json" -Body $body
```

**curl (macOS/Linux)**

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d '{}'
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"query":"How many players can play Codenames?"}'
```

> Windows tip: If you prefer curl in PowerShell, call **`curl.exe`** and keep JSON in single quotes or escape quotes.


## Evaluators

Run **inside** the container:

```bash
# list running containers to find the name (e.g., rag_boardgame-rag-1)
docker ps

# eval
docker compose exec rag python eval.py --base_url http://localhost:8000 --eval_file evalset.jsonl

# overfit check (leave-one-document-out)
docker compose exec rag python overfit_check.py \
  --base_url http://localhost:8000 \
  --eval_file evalset.jsonl \
  --data_dir /app/data
```

**Override settings at runtime (example):**

```bash
docker run --rm -d -p 8000:8000 \
  -e TOP_K=8 -e CONFIDENCE_THRESHOLD=0.65 \
  -v "$PWD/app/.data:/app/data:ro" \
  -v "$PWD/store:/app/store" \
  --name boardgame_rag \
  boardgame-rag:cpu
```

## Troubleshooting

* **Can’t reach service:** `docker ps --format "table {{.Names}}\t{{.Ports}}"` → ensure `0.0.0.0:8000->8000/tcp` is present.
* **Port in use:** map a different port (e.g., `-p 8001:8000`) and visit `http://localhost:8001`.
* **Index not persisting:** ensure `/app/store` is mounted (host folder or named volume). Both `INDEX_PATH` and `RECORDS_PATH` must exist to auto-load.
* **Logs & stop:**

  ```powershell
  docker compose logs -f rag
  docker compose down
  docker compose down -v   # also removes named volumes (clears FAISS index & HF cache)
  ```

* **Port in use**

  * Stop the process using 8000 (Windows):

    ```powershell
    (Get-NetTCPConnection -LocalPort 8000).OwningProcess
    Stop-Process -Id <PID> -Force
    ```
  * Or map a different host port: `-p 8001:8000` → visit `http://localhost:8001`.

* **Docker not running**

  * Start Docker Desktop; ensure context is Linux:

    ```powershell
    docker context use desktop-linux
    docker info
    ```

* **Index not persisting**

  * Make sure you mounted `/app/store` to a host folder or named volume.
  * On startup the service only loads if **both** files exist: `INDEX_PATH` and `RECORDS_PATH`.

* **VS Code “Ports” tab is empty**

  * It only shows ports when you’re attached to the container (Dev Containers). You can still hit `http://localhost:8000` from your host.

**If I had 2 more days:** I’d add Markdown ingestion and OCR for scanned PDFs, implement MMR/bm25+vector re-ranking for better answer quality, and calibrate the confidence gate with a small eval dashboard (Recall@k, latency, error slices). I’d also wire semantic caching + rate limiting, add simple auth and streaming responses, and expand tests (unit + e2e) with CI. Finally, I’d ship a Grafana-ready metrics dashboard, improve chunking (section-aware with TOC hints), and document known failure modes with reproducible examples.


### Credits

Built with ❤️ 
