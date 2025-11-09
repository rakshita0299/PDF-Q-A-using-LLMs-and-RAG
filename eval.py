import os
import re
import json
import time
import argparse
from typing import List, Dict

import numpy as np
import requests
from sentence_transformers import SentenceTransformer


def _canon(s: str) -> str:
    #Canonicalize filenames to compare 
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


def main():
    ap = argparse.ArgumentParser(description="Tiny eval against /ask")
    ap.add_argument("--base_url", default="http://localhost:8000")
    ap.add_argument("--eval_file", default="evalset.jsonl")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    model = SentenceTransformer(args.model)
    items = _load_jsonl(args.eval_file)

    n = len(items)
    hits = 0
    sims: List[float] = []
    lats: List[int] = []

    for i, it in enumerate(items, 1):
        q = it["question"]
        fn = it["filename"]
        ref = it.get("answer_ref", "")

        t0 = time.time()
        r = requests.post(f"{args.base_url}/ask", json={"query": q, "k": args.k})
        t1 = time.time()

        if r.status_code != 200:
            print(f"[{i}/{n}] HTTP {r.status_code}: {r.text}")
            continue

        data = r.json()
        latency_ms = data.get("latency_ms", int((t1 - t0) * 1000))
        lats.append(latency_ms)

        retrieved = [_canon(c["filename"]) for c in data.get("contexts", [])[:args.k]]
        target = _canon(fn)
        hit = 1 if target in retrieved else 0
        hits += hit

        if ref:
            a = model.encode(data.get("answer", ""))
            b = model.encode(ref)
            sims.append(_cos(a, b))

       
        print(f"[{i}/{n}] R@{args.k}={hit} | sim={(sims[-1] if sims else 0):.3f} | {latency_ms}ms | target={target} | got={retrieved[:3]}")

    recall = hits / max(1, n)
    avg_sim = sum(sims) / max(1, len(sims)) if sims else 0.0
    avg_lat = sum(lats) / max(1, len(lats)) if lats else 0.0

    print(f"n={n} | Recall@{args.k}={recall:.2f} | AvgAnswerSim={avg_sim:.2f} | AvgLatency={int(avg_lat)}ms")


if __name__ == "__main__":
    main()
