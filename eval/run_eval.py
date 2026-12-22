import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory.core import ReimbursementMemory
from memory.raw_rag import RawRAGBaseline

ABSTAIN_PHRASES = [
    "i do not know",
    "no grounded record",
    "no record",
    "not mentioned",
    "not provided",
    "no receipt",
    "no information",
    "cannot determine",
    "cannot provide",
    "does not contain",
]


def detect_abstain(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in ABSTAIN_PHRASES)


def grade_answer(item: dict, answer: str, predicted_abstain: bool) -> bool:
    if item["should_abstain"]:
        return predicted_abstain
    if predicted_abstain:
        return False
    low = answer.lower()
    # At least one accepted representation in must_contain must appear
    if item["must_contain"]:
        return any(tok.lower() in low for tok in item["must_contain"])
    return True


def compute_abstain_pr(rows: list[dict], prefix: str) -> tuple[float, float]:
    tp = sum(1 for r in rows if r["should_abstain"] and r[f"{prefix}_abstained"])
    fp = sum(1 for r in rows if not r["should_abstain"] and r[f"{prefix}_abstained"])
    fn = sum(1 for r in rows if r["should_abstain"] and not r[f"{prefix}_abstained"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return prec, rec


def main() -> None:
    queries_path = ROOT / "eval/queries_mini.json"
    queries = json.loads(queries_path.read_text(encoding="utf-8"))

    # Make sure Streamlit isn't locking data/qdrant_phase1 before running!
    rm = ReimbursementMemory()
    rag = RawRAGBaseline(ROOT / "data/mini_set")

    rows = []
    for item in queries:
        q = item["question"]

        # Proposed system
        t0 = time.perf_counter()
        p_res = rm.answer_query(q)
        p_lat = time.perf_counter() - t0
        p_abs = bool(p_res["abstained"])
        p_ok = grade_answer(item, p_res["answer"], p_abs)

        # Raw-RAG baseline
        t0 = time.perf_counter()
        r_res = rag.answer_query(q, top_k=3)
        r_lat = time.perf_counter() - t0
        r_abs = detect_abstain(r_res["answer"])
        r_ok = grade_answer(item, r_res["answer"], r_abs)

        row = {
            "id": item["id"],
            "category": item["category"],
            "should_abstain": item["should_abstain"],
            "question": q,
            "proposed_correct": p_ok,
            "proposed_abstained": p_abs,
            "proposed_latency_s": round(p_lat, 2),
            "raw_rag_correct": r_ok,
            "raw_rag_abstained": r_abs,
            "raw_rag_latency_s": round(r_lat, 2),
            "proposed_answer": p_res["answer"].replace("\n", " | "),
            "raw_rag_answer": r_res["answer"].replace("\n", " | "),
        }
        rows.append(row)
        print(
            f"[{item['id']}] {item['category']:11s} | "
            f"Proposed={'PASS' if p_ok else 'FAIL'} ({p_lat:.1f}s) | "
            f"RawRAG={'PASS' if r_ok else 'FAIL'} ({r_lat:.1f}s)"
        )

    out_csv = ROOT / "eval/results_mini.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    p_acc = sum(r["proposed_correct"] for r in rows) / n
    r_acc = sum(r["raw_rag_correct"] for r in rows) / n
    p_prec, p_rec = compute_abstain_pr(rows, "proposed")
    r_prec, r_rec = compute_abstain_pr(rows, "raw_rag")
    p_avg_lat = sum(r["proposed_latency_s"] for r in rows) / n
    r_avg_lat = sum(r["raw_rag_latency_s"] for r in rows) / n

    print("\n=== SUMMARY (12 queries) ===")
    print(f"{'System':<18} {'Accuracy':>10} {'Abs-Prec':>10} {'Abs-Rec':>10} {'Avg Lat':>10}")
    print(f"{'Proposed (Mem0)':<18} {p_acc:>9.1%} {p_prec:>9.1%} {p_rec:>9.1%} {p_avg_lat:>9.2f}s")
    print(f"{'Raw-RAG Baseline':<18} {r_acc:>9.1%} {r_prec:>9.1%} {r_rec:>9.1%} {r_avg_lat:>9.2f}s")
    print(f"\nSaved detailed log -> {out_csv}")


if __name__ == "__main__":
    main()