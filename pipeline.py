import sqlite3
from backend.schemas import InvoiceData
from backend.ml.predict import predict_invoice
from backend.llm.explainer import explain

conn = sqlite3.connect("data/inventory.db")
po, qty, dollars, freight = conn.execute(
    "SELECT PONumber, Quantity, Dollars, Freight FROM vendor_invoice LIMIT 1"
).fetchone()
conn.close()

inv = InvoiceData(po_number=po, invoice_quantity=qty,
                  invoice_dollars=dollars, freight=freight)
result = predict_invoice(inv)
print(result.model_dump_json(indent=2))

out = explain(inv, result)
print(out.source)
print(out.explanation)