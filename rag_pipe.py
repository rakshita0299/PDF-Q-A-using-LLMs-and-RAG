# rag_pipe.py
import os
import glob
import re
import pickle
from threading import Lock
from typing import List, Dict, Iterable, Optional

import faiss
import numpy as np
import pdfplumber
from sentence_transformers import SentenceTransformer


# data cleaning
def clean_text(text: str) -> str:
    text = re.sub(r'Page \d+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)  
    text = re.sub(r'\s+', ' ', text)             
    return text.strip()


def _chunk_text(text: str, chunk_size: int = 400, overlap: int = 50):

    import re
    SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])')
    sentences = SENT_SPLIT.split(text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    
    if not sentences:
        sentences = [text.strip()]

    # cap overlap to ~1/3 of chunk_size to avoid huge duplication
    overlap = max(0, min(overlap, max(0, chunk_size // 3)))

    chunks, buf, w = [], [], 0
    for s in sentences:
        sw = len(s.split())
        # if adding s would exceed the budget, flush current chunk
        if buf and (w + sw) > chunk_size:
            chunk = " ".join(buf).strip()
            yield chunk
            if overlap > 0:
                tail = chunk.split()[-overlap:]
                buf = [" ".join(tail)] if tail else []
                w = len(tail)
            else:
                buf, w = [], 0
        buf.append(s)
        w += sw

   
    if buf:
        yield " ".join(buf).strip()




# pdf
def load_pdf_texts(folder: str, chunk_size: int = 400, overlap: int = 60) -> List[Dict]:
    pdf_paths = sorted(glob.glob(os.path.join(folder, "*.pdf")))
    return load_pdf_texts_paths(pdf_paths, chunk_size, overlap)


def load_pdf_texts_paths(pdf_paths: Iterable[str], chunk_size: int = 400, overlap: int = 60) -> List[Dict]:
    docs: List[Dict] = []
    for pdf_file in pdf_paths:
        if not (os.path.isfile(pdf_file) and pdf_file.lower().endswith(".pdf")):
            continue
        with pdfplumber.open(pdf_file) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text(
                    x_tolerance=3, y_tolerance=3, layout=True, keep_blank_chars=True
                )
                if not text or not text.strip():
                    continue
                text = clean_text(text)
                for cid, chunk in enumerate(_chunk_text(text, chunk_size, overlap)):
                    docs.append({
                        "text": chunk,
                        "metadata": {
                            "filename": os.path.basename(pdf_file),
                            "page": i + 1,
                            "chunk_id": cid
                        }
                    })
    return docs


class RAGIndexer:
    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(embedding_model_name)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.records: List[Dict] = []
        self._lock = Lock()

    def _encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True).astype("float32")

    def build_index(self, docs: List[Dict]) -> None:
        with self._lock:
            self.records = [{
                "text": d["text"],
                "filename": d["metadata"]["filename"],
                "page": d["metadata"]["page"],
                "chunk_id": d["metadata"]["chunk_id"],
            } for d in docs]
            if not self.records:
                self.index = faiss.IndexFlatIP(384)  # harmless placeholder
                return
            vecs = self._encode([d["text"] for d in docs])
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
            assert self.index.ntotal == len(self.records)

    def add_docs(self, docs: List[Dict]) -> None:
        #Append docs to an existing index (creates if needed)
        if not docs:
            return
        with self._lock:
            vecs = self._encode([d["text"] for d in docs])
            if self.index is None:
                self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
            self.records.extend([{
                "text": d["text"],
                "filename": d["metadata"]["filename"],
                "page": d["metadata"]["page"],
                "chunk_id": d["metadata"]["chunk_id"],
            } for d in docs])
            assert self.index.ntotal == len(self.records)

    def search(self, query: str, top_k: int = 5, filename_filter: Optional[List[str]] = None) -> List[Dict]:
        
        if self.index is None or self.index.ntotal == 0:
            return []
        q = self.model.encode(query, normalize_embeddings=True).astype("float32").reshape(1, -1)
        D, I = self.index.search(q, top_k * 5)  # over-retrieve to allow filtering
        results: List[Dict] = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            rec = dict(self.records[idx])
            if filename_filter and rec["filename"] not in filename_filter:
                continue
            rec["score"] = float(score)
            results.append(rec)
            if len(results) >= top_k:
                break
        return results

    def save(self, index_path: str, records_path: str) -> None:
        with self._lock:
            if self.index is not None:
                faiss.write_index(self.index, index_path)
            with open(records_path, "wb") as f:
                pickle.dump(self.records, f)

    def load(self, index_path: str, records_path: str) -> None:
        with self._lock:
            self.index = faiss.read_index(index_path)
            with open(records_path, "rb") as f:
                self.records = pickle.load(f)

    def stats(self) -> Dict:
        return {
            "vectors": int(getattr(self.index, "ntotal", 0)),
            "records": len(self.records),
            "files": sorted({r["filename"] for r in self.records}),
        }



def compose_answer(query: str, retrieved_chunks: List[Dict]) -> str:
    if not retrieved_chunks:
        return "I couldn't find relevant information in the indexed documents."
    parts = []
    for i, c in enumerate(retrieved_chunks, 1):
        cite = f"[{i}] {c['filename']} p.{c['page']} (score={c.get('score', 0):.2f})"
        parts.append(f"{c['text']} {cite}")
    return "\n\n".join(parts)
