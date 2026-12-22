import json
import os
import sys
from pathlib import Path

import pdfplumber
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

AUTHORITY_SCORES = {
    "booking_email": 1,
    "receipt": 2,
    "invoice": 3,
}

SUPPORTED_EXTS = {".txt", ".eml", ".pdf"}

SYSTEM_PROMPT = """You extract structured expense reimbursement records from documents.
Return ONLY a single valid JSON object with these exact 9 keys:
- "type": one of "booking_email", "invoice", "receipt"
- "amount": number (the final/total amount as a float, e.g. 4400.0)
- "currency": 3-letter ISO currency code (e.g. "HKD")
- "date": ISO date string "YYYY-MM-DD"
- "vendor": merchant or hotel name string
- "trip_id": trip identifier string if present, else null
- "links": list of related reference IDs (e.g. ["HG-20261210", "TRIP-HK-2026"]), else []
- "authority": integer (1 for booking_email, 2 for receipt, 3 for invoice)
- "source": exact source filename provided by the user
"""


def read_document_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    return path.read_text(encoding="utf-8").strip()


def extract_record(client: OpenAI, path: Path) -> dict:
    raw_text = read_document_text(path)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Source filename: {path.name}\n\nDocument content:\n{raw_text}",
            },
        ],
    )
    record = json.loads(resp.choices[0].message.content)
    # Enforce authoritative fields deterministically
    record["source"] = path.name
    if record.get("type") in AUTHORITY_SCORES:
        record["authority"] = AUTHORITY_SCORES[record["type"]]
    return record


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <folder_path>")
        sys.exit(1)

    folder = Path(sys.argv[1])
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        print(f"No supported documents found in {folder}")
        sys.exit(1)

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("Error: DEEPSEEK_API_KEY not found in .env")
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    records = []
    for f in files:
        rec = extract_record(client, f)
        records.append(rec)

    out_path = folder.parent / f"{folder.name}_parsed.json"
    out_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(records)} clean JSON records -> {out_path}")


if __name__ == "__main__":
    main()
