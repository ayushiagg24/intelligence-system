import sys

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def main():
    if len(sys.argv) != 5:
        print("Usage: python tools/make_sample_invoice.py PO QTY DOLLARS FREIGHT")
        sys.exit(1)
    po, qty, dollars, freight = sys.argv[1:5]
    total = float(dollars) + float(freight)

    c = canvas.Canvas("sample_invoice.pdf", pagesize=A4)
    y = 800
    lines = [
        ("Helvetica-Bold", 18, "INVOICE"),
        ("Helvetica", 11, "Vendor: Sunrise Beverage Distributors"),
        ("Helvetica", 11, "Invoice Date: 2026-03-14"),
        ("Helvetica", 11, f"PO Number: {po}"),
        ("Helvetica", 11, ""),
        ("Helvetica", 11, f"Total Quantity: {qty}"),
        ("Helvetica", 11, f"Goods Amount: ${float(dollars):,.2f}"),
        ("Helvetica", 11, f"Freight: ${float(freight):,.2f}"),
        ("Helvetica-Bold", 11, f"Amount Due: ${total:,.2f}"),
    ]
    for font, size, text in lines:
        c.setFont(font, size)
        c.drawString(60, y, text)
        y -= 24
    c.save()
    print("Created sample_invoice.pdf")


if __name__ == "__main__":
    main()
