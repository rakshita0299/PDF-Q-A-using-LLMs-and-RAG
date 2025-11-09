import os
import re
import json
import time
import argparse
from typing import List, Dict, Tuple

import numpy as np
import requests
from sentence_transformers import SentenceTransformer


def _canon(s: str) -> str:
   #Canonicalize filenames
    stem = os.path.splitext(os.path.basename(s.strip()))[0].lower()
    stem = stem.replace("&", "and")
    stem = re.sub(r"[_\-\s]+", " ", stem).strip()
    stem = re.sub(r"\b(official|the|game|rules?|rulebook|handbook|manual|guide|instructions)\b", " ", stem)
    return re.sub(r"\s+", " ", stem).strip()


def _load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b))


def _list_pdfs(data_dir: str) -> List[str]:
    files = []
    for name in os.listdir(data_dir):
        if name.lower().endswith(".pdf"):
            files.append(name)
    return sorted(files)


def ask(base_url: str, query: str, k: int, allow_files: List[str] = None) -> Dict:
    body = {"query": query, "k": k}
    if allow_files is not None:
        body["filters"] = {"filename": allow_files}
    r = requests.post(f"{base_url}/ask", json=body, timeout=60)
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser(description="Overfitting check via Leave-One-Document-Out (LODO)")
    ap.add_argument("--base_url", default="http://localhost:8000")
    ap.add_argument("--eval_file", default="evalset.jsonl")
    ap.add_argument("--data_dir", default="./app/.data", help="Folder containing the PDFs ingested by the service")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    # thresholds for a simple risk rating
    ap.add_argument("--hi_drop", type=float, default=0.30, help="High risk if baseline_sim - lodo_sim >= this")
    ap.add_argument("--lo_sim", type=float, default=0.40, help="High risk if lodo_sim <= this")
    args = ap.parse_args()

    # Load eval and filenames
    items = _load_jsonl(args.eval_file)
    all_files = _list_pdfs(args.data_dir)  
    if not all_files:
        print(f"[WARN] No PDFs found in {args.data_dir}. Did you ingest this folder?")
    all_canon = [_canon(f) for f in all_files]

    
    enc = SentenceTransformer(args.model)

    n = len(items)
    base_hits = 0
    base_sims, lodo_sims = [], []
    base_lat, lodo_lat = [], []

    for i, it in enumerate(items, 1):
        q = it["question"]
        target_fn = it["filename"]
        target_c = _canon(target_fn)
        answer_ref = it.get("answer_ref", "")

        
        t0 = time.time()
        base_resp = ask(args.base_url, q, args.k)
        base_lat.append(base_resp.get("latency_ms", int((time.time() - t0) * 1000)))

        base_ctx = base_resp.get("contexts", [])
        base_answer = base_resp.get("answer", "")
        base_files = [_canon(c["filename"]) for c in base_ctx[:args.k]]
        base_hit = 1 if target_c in base_files else 0
        base_hits += base_hit

       
        if answer_ref:
            base_sim = _cos(enc.encode(base_answer), enc.encode(answer_ref))
        else:
            joined = " ".join(c.get("text", "") for c in base_ctx[:args.k])
            base_sim = _cos(enc.encode(base_answer), enc.encode(joined))
        base_sims.append(base_sim)

        
        allow_files = [f for f, fc in zip(all_files, all_canon) if fc != target_c]
        # If allowlist ends up empty (only one PDF), LODO can't run meaningfully
        if not allow_files:
            lodo_sims.append(0.0)
            lodo_lat.append(0)
            print(f"[{i}/{n}] SKIP LODO (only one PDF). base_hit={base_hit} base_sim={base_sim:.3f}")
            continue

        
        t1 = time.time()
        lodo_resp = ask(args.base_url, q, args.k, allow_files=allow_files)
        lodo_lat.append(lodo_resp.get("latency_ms", int((time.time() - t1) * 1000)))

        lodo_ctx = lodo_resp.get("contexts", [])
        lodo_answer = lodo_resp.get("answer", "")

        # Sanity
        lodo_files = [_canon(c["filename"]) for c in lodo_ctx[:args.k]]
        if target_c in lodo_files:
            print(f"[WARN] Target file '{target_fn}' appeared in LODO results despite filter.")

        
        if answer_ref:
            lodo_sim = _cos(enc.encode(lodo_answer), enc.encode(answer_ref))
        else:
            joined_lodo = " ".join(c.get("text", "") for c in lodo_ctx[:args.k])
            lodo_sim = _cos(enc.encode(lodo_answer), enc.encode(joined_lodo))
        lodo_sims.append(lodo_sim)

        
        print(f"[{i}/{n}] base_hit={base_hit} | base_sim={base_sim:.3f} | lodo_sim={lodo_sim:.3f} | drop={base_sim - lodo_sim:+.3f}")

    
    base_recall = base_hits / max(1, n)
    avg_base_sim = sum(base_sims) / max(1, len(base_sims)) if base_sims else 0.0
    avg_lodo_sim = sum(lodo_sims) / max(1, len(lodo_sims)) if lodo_sims else 0.0
    avg_base_lat = sum(base_lat) / max(1, len(base_lat)) if base_lat else 0.0
    avg_lodo_lat = sum(lodo_lat) / max(1, len(lodo_lat)) if lodo_lat else 0.0
    avg_drop = avg_base_sim - avg_lodo_sim

    
    if base_recall >= 0.9 and avg_base_sim >= 0.6 and (avg_drop >= args.hi_drop) and (avg_lodo_sim <= args.lo_sim):
        risk = "HIGH"
    elif avg_drop >= (args.hi_drop * 0.66):
        risk = "MEDIUM"
    else:
        risk = "LOW"

    print("\n=== Overfit Check Summary ===")
    print(f"n={n} | Base Recall@{args.k}={base_recall:.2f} | BaseSim={avg_base_sim:.2f} | LODO Sim={avg_lodo_sim:.2f} | Drop={avg_drop:.2f}")
    print(f"Avg Latency: base={int(avg_base_lat)}ms | lodo={int(avg_lodo_lat)}ms")
    print(f"Overfitting Risk: {risk}")
    if risk != "LOW":
        print("Hint: add more diverse questions, include more documents, or evaluate with held-out docs that were not ingested.")


if __name__ == "__main__":
    main()
