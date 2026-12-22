import os
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages).strip()
    return path.read_text(encoding="utf-8").strip()


class RawRAGBaseline:
    """1.6 Simple vector-search baseline: raw document text, no schema, no consolidation."""

    def __init__(self, docs_dir: Path = Path("data/mini_set")) -> None:
        self.docs_dir = Path(docs_dir)
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.llm = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )
        self.chunks: list[dict[str, str]] = []
        self.embeddings: np.ndarray | None = None
        self._index_documents()

    def _index_documents(self) -> None:
        texts = []
        for p in sorted(self.docs_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".txt", ".eml", ".pdf"}:
                text = _read_text(p)
                self.chunks.append({"source": p.name, "text": text})
                texts.append(text)
        if texts:
            vecs = self.embedder.encode(texts, normalize_embeddings=True)
            self.embeddings = np.asarray(vecs, dtype=np.float32)

    def answer_query(self, query: str, top_k: int = 3) -> dict[str, Any]:
        if self.embeddings is None or not self.chunks:
            return {"answer": "No documents indexed.", "retrieved": []}

        q_vec = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ q_vec
        top_idx = np.argsort(scores)[::-1][:top_k]

        retrieved = [
            {
                "source": self.chunks[i]["source"],
                "score": round(float(scores[i]), 4),
                "text": self.chunks[i]["text"],
            }
            for i in top_idx
        ]
        context = "\n\n---\n\n".join(
            f"[Source: {r['source']}]\n{r['text']}" for r in retrieved
        )
        resp = self.llm.chat.completions.create(
            model="deepseek-chat",
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "Answer the user's question using the retrieved document excerpts below.",
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nRetrieved Context:\n{context}",
                },
            ],
        )
        return {
            "answer": resp.choices[0].message.content.strip(),
            "retrieved": retrieved,
        }