"""Look up PO-level totals so the invoice itself only needs invoice fields."""
import os
import sqlite3
from typing import Optional

from backend.schemas import POTotals

DB_PATH = os.getenv("INVENTORY_DB", "data/inventory.db")


def get_po_totals(po_number: int) -> Optional[POTotals]:
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute( 
            """
            SELECT SUM(Quantity),
                   SUM(Dollars),
                   AVG(julianday(ReceivingDate) - julianday(PODate)),
                   COUNT(DISTINCT Brand)
            FROM purchases
            WHERE PONumber = ?
            """,
            (po_number,),
        ).fetchone()
    finally:
        conn.close()

    if row is None or row[0] is None:
        return None
    return POTotals(
        total_item_quantity=row[0],
        total_item_dollars=row[1],
        avg_receiving_delay=row[2],
        total_brands=row[3],
    )
