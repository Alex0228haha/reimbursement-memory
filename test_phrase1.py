import json
import shutil
from pathlib import Path

from memory.core import DEFAULT_DB, DEFAULT_QDRANT, ReimbursementMemory

# Start clean for a reproducible test
if DEFAULT_DB.exists():
    DEFAULT_DB.unlink()
if DEFAULT_QDRANT.exists():
    shutil.rmtree(DEFAULT_QDRANT)

rm = ReimbursementMemory()

records = json.loads(Path("data/mini_set_parsed.json").read_text(encoding="utf-8"))
print("=== 1.2 & 1.3 INGEST + CONSOLIDATE ===")
for rec in records:
    out = rm.ingest_record(rec)
    print(json.dumps(out, ensure_ascii=False))

print("\n=== REGISTRY STATE (check superseded flag!) ===")
for row in rm.registry.all_records():
    print(
        f"- {row['source']:20s} | auth={row['authority']} | "
        f"{row['currency']} {row['amount']:7.2f} | superseded={row['superseded']}"
    )

print("\n=== 1.4 & 1.5 QUERIES (Conflict / Abstention / Hidden Link) ===")
queries = json.loads(Path("data/mini_set/queries.json").read_text(encoding="utf-8"))
for q in queries:
    res = rm.answer_query(q["question"])
    print(f"\n[{q['id']} - {q['puzzle']}] {q['question']}")
    print(f"Abstained: {res['abstained']}")
    print(res["answer"])
