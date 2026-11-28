"""Feature 1: turn model + rule output into a plain-English explanation.

Design: Python computes every fact and number. The LLM only phrases them, so it
has nothing to invent. If the LLM call fails, a deterministic fallback is returned.
"""
from backend.llm.client import chat
from backend.schemas import ExplanationResponse, InvoiceData, PredictionResult

SYSTEM_PROMPT = """You are an accounts-payable assistant explaining why an invoice was flagged or cleared.
Rules:
- Use ONLY the facts provided. Do not add numbers, causes, vendor behaviour or advice that are not listed.
- Write 2-4 short sentences in plain English for a non-technical reviewer.
- Mention the rule-based reasons first, then the statistical signals.
- If the invoice is not flagged, say it looks normal and mention at most one supporting fact.
- If a fact says a PO is missing, say the invoice cannot be verified and needs manual review."""


def build_facts(invoice: InvoiceData, result: PredictionResult) -> list[str]:
    facts = []
    po = result.po_totals

    for rule in result.rules_fired:
        if rule == "NO_MATCHING_PO":
            facts.append(f"No purchase order was found for PO number {invoice.po_number}.")
        elif rule == "AMOUNT_MISMATCH" and po:
            diff = abs(invoice.invoice_dollars - po.total_item_dollars)
            facts.append(
                f"Invoice total ${invoice.invoice_dollars:,.2f} differs from the PO total "
                f"${po.total_item_dollars:,.2f} by ${diff:,.2f} (tolerance is $5)."
            )
        elif rule == "SLOW_RECEIVING" and po and po.avg_receiving_delay is not None:
            facts.append(
                f"Goods on this PO took {po.avg_receiving_delay:.1f} days on average to be received "
                f"(limit is 10 days)."
            )

    if result.flag_probability is not None:
        facts.append(f"The risk model scored this invoice {result.flag_probability:.0%} likely to be risky.")

    for f in result.top_factors:
        if abs(f.z_score) >= 1.0:
            direction = "higher" if f.z_score > 0 else "lower"
            facts.append(
                f"{f.feature} = {f.value:,.2f}, which is {abs(f.z_score):.1f} standard deviations "
                f"{direction} than typical."
            )

    facts.append(
        f"Actual freight is ${invoice.freight:,.2f} vs ${result.predicted_freight:,.2f} predicted "
        f"(gap ${result.freight_gap:+,.2f})."
    )
    facts.append("Final decision: FLAGGED for review." if result.flag else "Final decision: NOT flagged.")
    return facts


def explain(invoice: InvoiceData, result: PredictionResult) -> ExplanationResponse:
    facts = build_facts(invoice, result)
    user_prompt = "Facts:\n" + "\n".join(f"- {f}" for f in facts)

    try:
        text = chat(SYSTEM_PROMPT, user_prompt)
        if not text or not text.strip():
            raise ValueError("empty LLM response")
        source = "llm"
    except Exception:
        text = " ".join(facts)
        source = "fallback"

    return ExplanationResponse(explanation=text, facts_used=facts, source=source)