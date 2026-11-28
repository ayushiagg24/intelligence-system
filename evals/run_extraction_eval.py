"""Measure how accurately the invoice extractor reads synthetic invoice PDFs.

Run from the project root (notebooks/) with ml_env active:
    python evals/run_extraction_eval.py --n 30            # clean layouts
    python evals/run_extraction_eval.py --n 30 --hard     # harder layouts

Needs: pip install reportlab pdfplumber, and GROQ_API_KEY in .env.
Invoices are SYNTHETIC (5 different layouts, random values), so report the result as
"accuracy on N synthetic invoices". Real-world invoices will usually be harder.
"""
import argparse
import csv
import io
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from backend.llm import extractor as ex

OUT_DIR = Path(__file__).resolve().parent
VENDORS = ["Sunrise Beverage Distributors", "Harbor Wine Imports", "Maple Ridge Spirits",
           "Coastal Brewing Co", "Northgate Vineyards"]


def money(x: float) -> str:
    return f"{x:,.2f}"


def build_lines(t: int, c: dict) -> list[str]:
    po, qty, d, f = c["po"], c["qty"], c["dollars"], c["freight"]
    due = d + f
    common = [c["vendor"]]
    if t == 0:
        return common + ["INVOICE", f"Invoice No: INV-{c['inv']}", f"Invoice Date: {c['date']}",
                         f"PO Number: {po}", f"Total Quantity: {qty:,}", f"Goods Amount: ${money(d)}",
                         f"Freight: ${money(f)}", f"Amount Due: ${money(due)}"]
    if t == 1:
        return common + ["TAX INVOICE", f"Inv # {c['inv']}", f"Date {c['date']}",
                         f"Purchase Order #{po}", f"Qty: {qty:,}", f"Subtotal: {money(d)}",
                         f"Shipping: {money(f)}", f"Total Payable: {money(due)}"]
    if t == 2:
        return common + [f"Invoice {c['inv']}", f"P.O. No. {po}", f"Units shipped {qty:,}",
                         f"Merchandise Total (USD) {money(d)}", f"Freight Charges {money(f)}",
                         f"Balance Due {money(due)}"]
    if t == 3:
        return common + [f"INVOICE {c['inv']}", f"PO Ref: {po}", "Description    Qty    Amount",
                         f"Assorted goods    {qty:,}    {money(d)}", f"Shipping & Handling    {money(f)}",
                         f"TOTAL {money(due)}"]
    # t == 4: no freight line at all
    return common + [f"Invoice No. {c['inv']}", f"PO Number {po}", f"Quantity {qty:,}",
                     f"Invoice Amount ${money(d)}"]


def build_lines_hard(t: int, c: dict) -> list[str]:
    """Harder layouts: distractor numbers, line items, split label/value lines, prose."""
    po, qty, d, f = c["po"], c["qty"], c["dollars"], c["freight"]
    due = d + f
    if t == 0:  # many distractor numbers in the header
        return [c["vendor"], "INVOICE", f"Account: AC-{c['acct']}", f"Tel: (555) {c['phone']}",
                f"Invoice No: INV-{c['inv']}", f"Invoice Date: {c['date']}   Terms: Net 30",
                f"Customer PO: {po}", f"Total: {qty:,} units", f"Goods value: ${money(d)}",
                f"Freight: ${money(f)}", f"Amount due: ${money(due)}"]
    if t == 1:  # line items plus explicit totals
        q1, q2 = max(1, qty // 3), max(1, qty // 4)
        q3 = max(1, qty - q1 - q2)
        a1, a2 = round(d * 0.5, 2), round(d * 0.3, 2)
        a3 = round(d - a1 - a2, 2)
        return [c["vendor"], "INVOICE", f"Invoice {c['inv']}", f"PO {po}", "Item    Qty    Amount",
                f"Item A    {q1:,}    {money(a1)}", f"Item B    {q2:,}    {money(a2)}",
                f"Item C    {q3:,}    {money(a3)}", f"Total Units: {q1 + q2 + q3:,}",
                f"Subtotal: {money(a1 + a2 + a3)}", f"Freight: {money(f)}", f"Invoice Total: {money(a1 + a2 + a3 + f)}"]
    if t == 2:  # freight written in a sentence
        return [c["vendor"], f"Invoice {c['inv']}", f"Order reference: PO-{po}",
                f"We shipped {qty:,} units.", f"Goods total: ${money(d)}",
                f"Shipping and handling of ${money(f)} has been added to this invoice.",
                f"Please pay ${money(due)} by {c['date']}."]
    if t == 3:  # previous balance distractor
        prev = c["prev"]
        return [c["vendor"], "INVOICE", f"PO Number: {po}", f"Previous balance: ${money(prev)}",
                f"Merchandise ({qty:,} units): ${money(d)}", f"Freight: ${money(f)}",
                f"AMOUNT DUE: ${money(due + prev)}"]
    # t == 4: label on one line, value on the next
    return [c["vendor"], "INVOICE", "Page 1 of 1", "Invoice No", f"{c['inv']}", "Customer PO", f"{po}",
            "Units", f"{qty:,}", "Goods", f"${money(d)}", "Freight", f"${money(f)}", "Total Due", f"${money(due)}"]


def make_cases(n: int, seed: int, hard: bool = False) -> list[dict]:
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        t = i % 5
        cases.append({
            "id": i + 1, "template": t, "vendor": rng.choice(VENDORS),
            "po": rng.randint(8000, 9999), "qty": rng.randint(12 if hard else 1, 2500),
            "dollars": round(rng.uniform(20, 5000), 2),
            "freight": 0.0 if (t == 4 and not hard) else round(rng.uniform(1, 80), 2),
            "inv": rng.randint(10000, 99999),
            "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "acct": rng.randint(100000, 999999), "phone": f"{rng.randint(100, 999)}-{rng.randint(1000, 9999)}",
            "prev": round(rng.uniform(50, 900), 2), "hard": hard,
        })
    return cases


def to_pdf_bytes(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    y = 800
    for i, line in enumerate(lines):
        c.setFont("Helvetica-Bold" if i < 2 else "Helvetica", 12)
        c.drawString(60, y, line)
        y -= 26
    c.save()
    return buf.getvalue()


def close(a, b) -> bool:
    return abs(float(a) - float(b)) < 0.01


def run(n=30, seed=42, sleep=1.0, hard=False):
    cases = make_cases(n, seed, hard)
    rows = []
    for c in cases:
        row = {"id": c["id"], "template": c["template"], "t_po": c["po"], "t_qty": c["qty"],
               "t_dollars": c["dollars"], "t_freight": c["freight"]}
        try:
            builder = build_lines_hard if hard else build_lines
            text = ex.pdf_to_text(to_pdf_bytes(builder(c["template"], c)))
            res = ex.extract_invoice(text)
            inv = res.invoice
            row.update(p_po=inv.po_number, p_qty=inv.invoice_quantity, p_dollars=inv.invoice_dollars,
                       p_freight=inv.freight, warnings=len(res.warnings), error="")
            row.update(ok_po=inv.po_number == c["po"], ok_qty=close(inv.invoice_quantity, c["qty"]),
                       ok_dollars=close(inv.invoice_dollars, c["dollars"]),
                       ok_freight=close(inv.freight, c["freight"]))
        except ex.ExtractionError as e:
            row.update(p_po="", p_qty="", p_dollars="", p_freight="", warnings=0, error=str(e)[:80],
                       ok_po=False, ok_qty=False, ok_dollars=False, ok_freight=False)
        row["all_ok"] = all(row[k] for k in ("ok_po", "ok_qty", "ok_dollars", "ok_freight"))
        rows.append(row)
        print(f"[{c['id']:>2}/{n}] template {c['template']} all_ok={row['all_ok']} warnings={row['warnings']} {row['error']}")
        time.sleep(sleep)
    return rows


def summarize(rows, hard=False) -> str:
    n = len(rows)
    pct = lambda k: 100 * sum(r[k] for r in rows) / n
    failed = sum(1 for r in rows if r["error"])
    wrong = [r for r in rows if not r["all_ok"] and not r["error"]]
    caught = sum(1 for r in wrong if r["warnings"] > 0)
    lines = [
        f"# Extraction eval ({n} synthetic invoices, 5 {'hard' if hard else 'clean'} layouts)", "",
        "| Metric | Result |", "|---|---|",
        f"| PO number accuracy | {pct('ok_po'):.1f}% |",
        f"| Quantity accuracy | {pct('ok_qty'):.1f}% |",
        f"| Invoice dollars accuracy | {pct('ok_dollars'):.1f}% |",
        f"| Freight accuracy | {pct('ok_freight'):.1f}% |",
        f"| All 4 fields correct | {pct('all_ok'):.1f}% |",
        f"| Extraction failures (error shown to user) | {failed} / {n} |",
        f"| Wrong invoices that also raised a warning | {caught} / {len(wrong)} |",
        "", "Failures count as wrong. Invoices are synthetic; real-world accuracy may be lower.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hard", action="store_true", help="use harder layouts")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between LLM calls")
    a = ap.parse_args()

    rows = run(a.n, a.seed, a.sleep, a.hard)
    suffix = "_hard" if a.hard else ""
    with open(OUT_DIR / f"extraction_results{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, a.hard)
    (OUT_DIR / f"extraction_summary{suffix}.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)