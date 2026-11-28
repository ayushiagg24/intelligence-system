"""Deterministic business rules (the same logic used to create flag_invoice labels).

Rules are exact, so they live in code, not in an ML model.
"""
from typing import Optional

from backend.schemas import InvoiceData, POTotals

AMOUNT_TOLERANCE = 5.0      # dollars
MAX_RECEIVING_DELAY = 10.0  # days


def evaluate_rules(invoice: InvoiceData, po: Optional[POTotals]) -> list[str]:
    if po is None:
        return ["NO_MATCHING_PO"]

    fired = []
    if abs(invoice.invoice_dollars - po.total_item_dollars) > AMOUNT_TOLERANCE:
        fired.append("AMOUNT_MISMATCH")
    if po.avg_receiving_delay is not None and po.avg_receiving_delay > MAX_RECEIVING_DELAY:
        fired.append("SLOW_RECEIVING")
    return fired
