import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mem0 import Memory
from openai import OpenAI

load_dotenv()

USER_ID = "alex"
DEFAULT_DB = Path("data/registry.db")
DEFAULT_QDRANT = Path("data/qdrant_phase1")


def record_to_fact_text(rec: dict[str, Any]) -> str:
    """Turn a parsed JSON record into a clean, searchable fact sentence."""
    links_str = ", ".join(rec.get("links") or []) or "none"
    return (
        f"[{rec['type']}] Vendor: {rec['vendor']} | "
        f"Amount: {rec['currency']} {rec['amount']:.2f} | "
        f"Date: {rec['date']} | "
        f"Trip ID: {rec.get('trip_id') or 'none'} | "
        f"Links: {links_str} | "
        f"Source: {rec['source']}"
    )


class SideRegistry:
    """SQLite side table keyed by Mem0 memory_id (preserves add-only audit trail)."""

    def __init__(self, db_path: Path = DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                memory_id TEXT PRIMARY KEY,
                type TEXT,
                amount REAL,
                currency TEXT,
                date TEXT,
                vendor TEXT,
                trip_id TEXT,
                links TEXT,
                authority INTEGER,
                superseded INTEGER DEFAULT 0,
                superseded_by TEXT,
                source TEXT,
                fact_text TEXT
            )
            """
        )
        self.conn.commit()

    def insert(self, memory_id: str, rec: dict[str, Any], fact_text: str) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO records
            (memory_id, type, amount, currency, date, vendor, trip_id, links,
             authority, superseded, superseded_by, source, fact_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
            """,
            (
                memory_id,
                rec.get("type"),
                float(rec.get("amount", 0.0)),
                rec.get("currency", "HKD"),
                rec.get("date", ""),
                rec.get("vendor", ""),
                rec.get("trip_id"),
                json.dumps(rec.get("links") or []),
                int(rec.get("authority", 1)),
                rec.get("source", ""),
                fact_text,
            ),
        )
        self.conn.commit()

    def get(self, memory_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM records WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["links"] = json.loads(d["links"] or "[]")
        d["superseded"] = bool(d["superseded"])
        return d

    def all_records(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM records ORDER BY date DESC, authority DESC"
        ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["links"] = json.loads(d["links"] or "[]")
            d["superseded"] = bool(d["superseded"])
            out.append(d)
        return out

    def mark_superseded(self, old_memory_id: str, new_memory_id: str) -> None:
        self.conn.execute(
            "UPDATE records SET superseded = 1, superseded_by = ? WHERE memory_id = ?",
            (new_memory_id, old_memory_id),
        )
        self.conn.commit()


def build_mem0(qdrant_path: Path = DEFAULT_QDRANT) -> Memory:
    config = {
        "llm": {
            "provider": "deepseek",
            "config": {
                "model": "deepseek-chat",
                "api_key": os.getenv("DEEPSEEK_API_KEY"),
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": "sentence-transformers/all-MiniLM-L6-v2",
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "reimbursement_phase1",
                "embedding_model_dims": 384,
                "path": str(qdrant_path),
            },
        },
    }
    return Memory.from_config(config)


class ReimbursementMemory:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB,
        qdrant_path: Path = DEFAULT_QDRANT,
        user_id: str = USER_ID,
    ) -> None:
        self.user_id = user_id
        self.registry = SideRegistry(db_path)
        self.memory = build_mem0(qdrant_path)
        self.llm = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )

    def ingest_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        """1.2 Add-only write to Mem0 + insert into SQLite + 1.3 consolidate."""
        fact_text = record_to_fact_text(rec)
        res = self.memory.add(
            fact_text,
            user_id=self.user_id,
            metadata=rec,
            infer=False,
        )
        results = res.get("results", [])
        if not results:
            return {"status": "skipped_duplicate", "source": rec.get("source"), "conflicts": []}

        memory_id = results[0]["id"]
        self.registry.insert(memory_id, rec, fact_text)
        conflicts = self.consolidate(memory_id, rec)
        return {
            "status": results[0].get("event", "ADD"),
            "memory_id": memory_id,
            "source": rec.get("source"),
            "conflicts": conflicts,
        }

    def consolidate(self, new_id: str, new_rec: dict[str, Any]) -> list[str]:
        """
        1.3 Detect conflicts for the same vendor + (same date OR same trip_id OR overlapping links)
        with a different amount. Mark lower-authority record as superseded (never delete).
        """
        superseded_ids = []
        new_vendor = (new_rec.get("vendor") or "").strip().lower()
        new_date = new_rec.get("date") or ""
        new_trip = new_rec.get("trip_id")
        new_links = set(new_rec.get("links") or [])
        new_auth = int(new_rec.get("authority", 1))
        new_amt = float(new_rec.get("amount", 0.0))

        for old in self.registry.all_records():
            if old["memory_id"] == new_id or old["superseded"]:
                continue
            old_vendor = (old.get("vendor") or "").strip().lower()
            if not old_vendor or old_vendor != new_vendor:
                continue

            same_date = bool(new_date and old.get("date") == new_date)
            same_trip = bool(new_trip and old.get("trip_id") == new_trip)
            shared_links = bool(new_links & set(old.get("links") or []))
            diff_amount = abs(float(old.get("amount", 0.0)) - new_amt) > 1e-6

            if (same_date or same_trip or shared_links) and diff_amount:
                old_auth = int(old.get("authority", 1))
                if new_auth > old_auth:
                    self.registry.mark_superseded(old["memory_id"], new_id)
                    superseded_ids.append(old["memory_id"])
                elif old_auth > new_auth:
                    self.registry.mark_superseded(new_id, old["memory_id"])
                    superseded_ids.append(new_id)
        return superseded_ids

    def retrieve(self, query: str, top_k: int = 20, include_superseded: bool = False) -> list[dict[str, Any]]:
        """1.4 Search Mem0, join SQLite registry, filter superseded, rerank by authority then date."""
        raw = self.memory.search(query, filters={"user_id": self.user_id}, limit=top_k)
        hits = raw.get("results", [])
        joined = []
        for h in hits:
            rec = self.registry.get(h["id"])
            if not rec:
                continue
            rec["score"] = round(float(h.get("score", 0.0)), 4)
            if not include_superseded and rec["superseded"]:
                continue
            joined.append(rec)

        joined.sort(key=lambda r: (r["authority"], r["date"], r["score"]), reverse=True)
        return joined

    def _read_raw_excerpt(self, source: str, max_chars: int = 400) -> str:
        path = Path("data/mini_set") / source
        if not path.exists():
            return ""
        if path.suffix.lower() == ".pdf":
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                text = "\n".join(p.extract_text() or "" for p in pdf.pages).strip()
        else:
            text = path.read_text(encoding="utf-8").strip()
        return " ".join(text.split())[:max_chars]

    def answer_query(self, query: str, min_score: float = 0.25) -> dict[str, Any]:
        """1.5 Grounded answer with schema links, raw evidence span, and explicit abstention."""
        active_recs = self.retrieve(query, top_k=20, include_superseded=False)
        all_hits = self.retrieve(query, top_k=20, include_superseded=True)
        checked_sources = [r["source"] for r in all_hits]

        evidence_block = "\n".join(
            f"- ({r['source']}, type={r['type']}, authority={r['authority']}, date={r['date']}, "
            f"trip_id={r['trip_id']}, links={r['links']}) "
            f"{r['vendor']}: {r['currency']} {r['amount']:.2f} | "
            f"excerpt=\"{self._read_raw_excerpt(r['source'])}\""
            for r in active_recs
        )

        system_prompt = (
            "You are a strict reimbursement assistant. Answer ONLY using the ACTIVE EVIDENCE provided below.\n"
            "Rules:\n"
            "1. Use both the structured schema fields (including links, date, trip_id) AND the verbatim excerpt.\n"
            "2. You SHOULD compute sums/totals across matching active records (e.g. by trip, date, or category).\n"
            "3. If the evidence does NOT contain a record for the specific expense/item asked about, "
            "you MUST abstain and start your reply with: \"I do not know - no grounded record was found.\"\n"
            "4. Never guess, estimate, or invent any missing expense or amount.\n"
            "5. Always cite the exact source filename(s) supporting your answer."
        )

        resp = self.llm.chat.completions.create(
            model="deepseek-chat",
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n\n"
                        f"Active Evidence (superseded records already excluded):\n{evidence_block or 'NONE'}"
                    ),
                },
            ],
        )
        answer = resp.choices[0].message.content.strip()
        abstained = answer.lower().startswith("i do not know")

        if abstained:
            answer = f"{answer}\nChecked sources: {', '.join(checked_sources) or 'none'}"

        return {
            "query": query,
            "answer": answer,
            "abstained": abstained,
            "active_evidence": active_recs,
            "all_evidence_checked": all_hits,
        }
