import json
from pathlib import Path

OUT_DIR = Path("data/mini_set")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_simple_pdf(path: Path, lines: list[str]) -> None:
    """Create a minimal valid single-page PDF readable by pdfplumber (no extra deps)."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content_ops = ["BT", "/F1 11 Tf", "50 760 Td", "16 TL"]
    for i, line in enumerate(lines):
        if i == 0:
            content_ops.append(f"({esc(line)}) Tj")
        else:
            content_ops.append(f"T* ({esc(line)}) Tj")
    content_ops.append("ET")
    stream = "\n".join(content_ops).encode("latin-1", errors="replace")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(pdf)


# 1) Booking confirmation email (estimate: HKD 2000/night x 2 = HKD 4000)
(OUT_DIR / "booking_email.txt").write_text(
    """From: reservations@harbourgrand.example
To: alex@company.example
Subject: Booking Confirmation - Harbour Grand Hotel Hong Kong (Ref: HG-20261210)
Date: 2026-12-10
Trip ID: TRIP-HK-2026

Dear Alex,
This confirms your reservation for 2 nights (12 Dec 2026 - 14 Dec 2026).
Room Rate Estimate: HKD 2000 per night (before taxes and service charge).
Estimated Total: HKD 4000.00
Note: Final charges will be confirmed on the checkout invoice.
""",
    encoding="utf-8",
)

# 2) Final invoice PDF (actual: HKD 2200/night x 2 = HKD 4400 incl. tax)
write_simple_pdf(
    OUT_DIR / "final_invoice.pdf",
    [
        "FINAL TAX INVOICE",
        "Vendor: Harbour Grand Hotel Hong Kong",
        "Invoice Ref: INV-HG-20261214",
        "Booking Ref: HG-20261210",
        "Trip ID: TRIP-HK-2026",
        "Date: 2026-12-14",
        "Stay: 12 Dec 2026 - 14 Dec 2026 (2 nights)",
        "Room Charge: HKD 4000.00",
        "Tax & 10% Service Charge: HKD 400.00",
        "Total Amount Paid: HKD 4400.00 (HKD 2200/night incl. tax)",
    ],
)

# 3) Receipt 1: Client dinner
(OUT_DIR / "receipt_dinner.txt").write_text(
    """RECEIPT
Vendor: Yum Cha Central
Date: 2026-12-12
Trip ID: TRIP-HK-2026
Category: Meals
Items: Business dinner with client
Total Paid: HKD 680.00
Payment: Corporate Visa
""",
    encoding="utf-8",
)

# 4) Receipt 2: MTR transit
(OUT_DIR / "receipt_mtr.txt").write_text(
    """RECEIPT
Vendor: MTR Corporation
Date: 2026-12-12
Trip ID: TRIP-HK-2026
Category: Transit
Route: Central <-> Quarry Bay (client office)
Total Paid: HKD 48.00
Payment: Octopus Card
""",
    encoding="utf-8",
)

# 5) Receipt 3: Coffee meeting
(OUT_DIR / "receipt_coffee.txt").write_text(
    """RECEIPT
Vendor: Blue Bottle Coffee Central
Date: 2026-12-13
Trip ID: TRIP-HK-2026
Category: Meals
Items: 2x Latte (project sync)
Total Paid: HKD 95.00
Payment: Corporate Visa
""",
    encoding="utf-8",
)

# Queries (separate from the 5 ingested documents)
queries = [
    {
        "id": "Q1",
        "puzzle": "conflict",
        "question": "How much was my Hong Kong hotel?",
        "expected": "HKD 4400.00 (HKD 2200/night incl. tax) from final_invoice.pdf, superseding the booking estimate of HKD 4000.00.",
    },
    {
        "id": "Q2",
        "puzzle": "abstention",
        "question": "How much was the airport taxi?",
        "expected": "I do not know - no airport taxi receipt or record exists in the evidence.",
    },
    {
        "id": "Q3",
        "puzzle": "hidden_link",
        "question": "What is my total reimbursable spend for the Hong Kong trip?",
        "expected": "HKD 5223.00 (Hotel 4400 + Dinner 680 + MTR 48 + Coffee 95).",
    },
]
(OUT_DIR / "queries.json").write_text(
    json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8"
)

print(f"Created mini set in {OUT_DIR.resolve()}")
for p in sorted(OUT_DIR.iterdir()):
    print(" -", p.name)
