import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from inference.predict_freight import predict_freight_cost
from inference.predict_invoice_flag import predict_invoice_flag

from backend.schemas import InvoiceData
from backend.ml.predict import predict_invoice
from backend.llm.explainer import explain
from backend.llm.extractor import ExtractionError, extract_invoice, pdf_to_text
from backend.llm.data_agent import ask


def safe(text: str) -> str:
    """Escape $ for Streamlit and normalise odd Unicode spaces/hyphens from the LLM."""
    for ch in ("\u202f", "\u00a0", "\u2009", "\u2007"):
        text = text.replace(ch, " ")
    for ch in ("\u2011", "\u2010", "\u2212"):
        text = text.replace(ch, "-")
    return text.replace("$", r"\$")


def render_analysis(invoice: InvoiceData):
    """Run rules + ML + LLM explanation for one invoice and show the result."""
    try:
        with st.spinner("Analyzing invoice..."):
            result = predict_invoice(invoice)
            explanation = explain(invoice, result)
    except Exception as e:
        st.error(f"Could not analyze this invoice: {e}")
        return

    if result.flag:
        st.error("⚠️ Invoice requires **MANUAL APPROVAL**")
    else:
        st.success("✅ Invoice is **SAFE for Auto-Approval**")

    if result.status == "no_matching_po":
        st.warning("No purchase order was found for this PO number, so the invoice cannot be verified.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Freight", f"${result.predicted_freight:,.2f}")
    m2.metric("Actual Freight", f"${invoice.freight:,.2f}")
    if result.flag_probability is not None:
        m3.metric("Risk Score", f"{result.flag_probability:.0%}")

    if result.rules_fired:
        st.markdown("**Rules triggered:** " + ", ".join(result.rules_fired))

    st.markdown("### 💬 Why this decision?")
    st.markdown(safe(explanation.explanation))
    if explanation.source == "fallback":
        st.caption("AI explanation unavailable, showing the raw facts instead.")

    with st.expander("Facts used to generate this explanation"):
        for fact in explanation.facts_used:
            st.markdown(f"- {safe(fact)}")


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Vendor Invoice Intelligence Portal",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# Header Section
# --------------------------------------------------

st.markdown("""
# 📦 Vendor Invoice Intelligence Portal
### AI-Driven Freight Cost Prediction & Invoice Risk Flagging

This internal analytics portal leverages machine learning to

- **Forecast freight costs accurately**
- **Detect risky or abnormal vendor invoices**
- **Reduce financial leakage and manual workload**
""")

st.divider()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("🔍 Model Selection")

selected_model = st.sidebar.radio(
    "Choose Prediction Module",
    [
        "Freight Cost Prediction",
        "Invoice Manual Approval Flag",
        "AI Invoice Analysis",
        "Upload Invoice (PDF)",
        "Ask Your Data"
    ]
)

st.sidebar.markdown("""
---
**Business Impact**
- 📉 Improved cost forecasting
- 🚨 Reduced invoice fraud & anomalies
- ⚙ Faster finance operations
""")

# --------------------------------------------------
# Freight Cost Prediction
# --------------------------------------------------

if selected_model == "Freight Cost Prediction":

    st.subheader("🚚 Freight Cost Prediction")

    st.markdown("""
**Objective:**  
Predict freight cost for a vendor invoice using **Quantity** and **Invoice Dollars**
to support budgeting, forecasting, and vendor negotiations.
""")

    with st.form("freight_form"):
        col1, col2 = st.columns(2)

        with col1:
            quantity = st.number_input(
                "📦 Quantity",
                min_value=1,
                value=1200
            )

        with col2:
            dollars = st.number_input(
                "💰 Invoice Dollars",
                min_value=1.0,
                value=18500.0
            )

        submit_freight = st.form_submit_button("🔮 Predict Freight Cost")

    if submit_freight:
        input_data = {
            "Dollars": [dollars]
        }

        prediction = predict_freight_cost(input_data)["Predicted_Freight"]

        st.success("Prediction completed successfully.")

        st.metric(
            label="📊 Estimated Freight Cost",
            value=f"${prediction[0]:,.2f}"
        )

# --------------------------------------------------
# Invoice Flag Prediction
# --------------------------------------------------

elif selected_model == "Invoice Manual Approval Flag":

    st.subheader("🚨 Invoice Manual Approval Prediction")

    st.markdown("""
**Objective:**  
Predict whether a vendor invoice should be **flagged for manual approval**
based on abnormal cost, freight, or delivery patterns.
""")

    with st.form("invoice_flag_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            invoice_quantity = st.number_input(
                "Invoice Quantity",
                min_value=1,
                value=50
            )

            freight = st.number_input(
                "Freight Cost",
                min_value=0.0,
                value=1.73
            )

        with col2:
            invoice_dollars = st.number_input(
                "Invoice Dollars",
                min_value=1.0,
                value=352.95
            )

            total_item_quantity = st.number_input(
                "Total Item Quantity",
                min_value=1,
                value=162
            )

        with col3:
            total_item_dollars = st.number_input(
                "Total Item Dollars",
                min_value=1.0,
                value=2476.0
            )

        submit_flag = st.form_submit_button("🧠 Evaluate Invoice Risk")

    if submit_flag:
        input_data = {
            "invoice_quantity": [invoice_quantity],
            "invoice_dollars": [invoice_dollars],
            "Freight": [freight],
            "total_item_quantity": [total_item_quantity],
            "total_item_dollars": [total_item_dollars]
        }

        flag_prediction = predict_invoice_flag(input_data)["Predicted_Flag"]

        is_flagged = bool(flag_prediction[0])

        if is_flagged:
            st.error("⚠️ Invoice requires **MANUAL APPROVAL**")
        else:
            st.success("✅ Invoice is **SAFE for Auto-Approval**")

# --------------------------------------------------
# AI Invoice Analysis (rules + ML + LLM explanation)
# --------------------------------------------------

elif selected_model == "AI Invoice Analysis":

    st.subheader("🤖 AI Invoice Analysis")

    st.markdown("""
**Objective:**  
Enter an invoice and its PO number. The system checks it against the purchase order,
applies business rules, scores risk with the ML model, and explains the decision in plain English.
""")

    with st.form("ai_analysis_form"):
        col1, col2 = st.columns(2)

        with col1:
            po_number = st.number_input("PO Number", min_value=1, step=1)
            ai_invoice_quantity = st.number_input("Invoice Quantity", min_value=0.0, value=6.0)

        with col2:
            ai_invoice_dollars = st.number_input("Invoice Dollars", min_value=0.0, value=214.26)
            ai_freight = st.number_input("Freight Cost", min_value=0.0, value=3.47)

        submit_ai = st.form_submit_button("🔍 Analyze Invoice")

    if submit_ai:
        try:
            invoice = InvoiceData(
                po_number=int(po_number),
                invoice_quantity=ai_invoice_quantity,
                invoice_dollars=ai_invoice_dollars,
                freight=ai_freight,
            )
        except Exception as e:
            st.error(f"Invalid input: {e}")
            st.stop()
        render_analysis(invoice)

# --------------------------------------------------
# Upload Invoice (PDF / text -> LLM extraction -> analysis)
# --------------------------------------------------

elif selected_model == "Upload Invoice (PDF)":

    st.subheader("📄 Upload Invoice")

    st.markdown("""
**Objective:**  
Upload a text-based invoice PDF (or paste its text). The AI extracts the fields, you review
and correct them, and then the full risk analysis runs.
""")

    uploaded = st.file_uploader("Invoice PDF", type=["pdf"])
    pasted = st.text_area("...or paste the invoice text", height=140)

    if st.button("✨ Extract fields"):
        st.session_state.pop("extraction", None)
        try:
            if uploaded is not None:
                text = pdf_to_text(uploaded.getvalue())
            elif pasted.strip():
                text = pasted.strip()
            else:
                raise ExtractionError("Upload a PDF or paste the invoice text first.")

            with st.spinner("Reading invoice..."):
                extraction = extract_invoice(text)

            st.session_state["extraction"] = extraction
            st.session_state["extraction_id"] = st.session_state.get("extraction_id", 0) + 1
        except ExtractionError as e:
            st.error(str(e))

    extraction = st.session_state.get("extraction")

    if extraction is not None:
        inv = extraction.invoice
        eid = st.session_state["extraction_id"]

        st.markdown("### ✏️ Review extracted fields")
        st.caption("The AI can make mistakes. Check every value before analyzing.")
        for w in extraction.warnings:
            st.warning(w)

        with st.form("review_form"):
            col1, col2 = st.columns(2)
            with col1:
                r_po = st.number_input("PO Number", min_value=1, step=1,
                                       value=int(inv.po_number), key=f"po_{eid}")
                r_qty = st.number_input("Invoice Quantity", min_value=0.0,
                                        value=float(inv.invoice_quantity), key=f"qty_{eid}")
            with col2:
                r_dollars = st.number_input("Invoice Dollars", min_value=0.0,
                                            value=float(inv.invoice_dollars), key=f"dol_{eid}")
                r_freight = st.number_input("Freight Cost", min_value=0.0,
                                            value=float(inv.freight), key=f"fr_{eid}")
            if inv.vendor_name:
                st.caption(f"Vendor on invoice: {inv.vendor_name}")
            submit_review = st.form_submit_button("🔍 Confirm & Analyze")

        if submit_review:
            reviewed = InvoiceData(
                po_number=int(r_po),
                invoice_quantity=r_qty,
                invoice_dollars=r_dollars,
                freight=r_freight,
                vendor_name=inv.vendor_name,
                invoice_date=inv.invoice_date,
            )
            render_analysis(reviewed)

# --------------------------------------------------
# Ask Your Data (LLM tool calling over safe analytics functions)
# --------------------------------------------------

else:

    st.subheader("💬 Ask Your Data")

    st.markdown("""
**Objective:**  
Ask questions about all vendor invoices in plain English. The AI can only call a fixed set of
safe analytics functions, so every number comes from the database, never from the AI's memory.
""")
    st.caption('"Flagged" here means rule-flagged: amount mismatch vs PO, slow receiving, or no matching PO.')

    examples = [
        "How many invoices are rule-flagged, and why?",
        "Which vendors have the most flagged invoices?",
        "Show invoices where freight is a very high share of the invoice amount",
        "How did freight cost change month by month?",
    ]
    st.markdown("**Try an example:**")
    ex_cols = st.columns(2)
    for i, ex in enumerate(examples):
        if ex_cols[i % 2].button(ex, key=f"ex_{i}"):
            st.session_state["data_q"] = ex

    question = st.text_input("Your question", key="data_q")

    if st.button("Ask") and question.strip():
        with st.spinner("Looking at the data..."):
            result = ask(question)

        if result.ok:
            st.markdown(safe(result.answer))
        else:
            st.error(safe(result.answer))

        if result.calls:
            with st.expander("How this was answered (tools called)"):
                for c in result.calls:
                    st.markdown(f"**{c['tool']}** with `{c['args']}`")
                    st.json(c["result"])