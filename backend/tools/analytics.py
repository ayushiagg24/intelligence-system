"""Safe, read-only analytics functions the LLM may call (feature 2).

The LLM never writes SQL or code. It only picks one of these functions and its
arguments. "Flagged" here means RULE-flagged (same rules as backend/ml/rules.py):
amount mismatch vs PO total, slow receiving, or no matching PO.
"""
import json
import os
import sqlite3
from functools import lru_cache

import pandas as pd

from backend.ml.rules import AMOUNT_TOLERANCE, MAX_RECEIVING_DELAY

DB_PATH = os.getenv("INVENTORY_DB", "data/inventory.db")
UNKNOWN_VENDOR = "(unknown)"


@lru_cache(maxsize=1)
def _invoices() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(vendor_invoice)")}
        vendor_sql = "vi.VendorName" if "VendorName" in cols else f"'{UNKNOWN_VENDOR}'"
        df = pd.read_sql_query(
            f"""
            WITH purchase_agg AS (
                SELECT PONumber,
                       SUM(Dollars) AS po_dollars,
                       AVG(julianday(ReceivingDate) - julianday(PODate)) AS receiving_delay
                FROM purchases
                GROUP BY PONumber
            )
            SELECT vi.PONumber AS po_number,
                   {vendor_sql} AS vendor,
                   vi.InvoiceDate AS invoice_date,
                   vi.Quantity AS quantity,
                   vi.Dollars AS dollars,
                   vi.Freight AS freight,
                   pa.po_dollars,
                   pa.receiving_delay
            FROM vendor_invoice vi
            LEFT JOIN purchase_agg pa ON vi.PONumber = pa.PONumber
            """,
            conn,
        )
    finally:
        conn.close()
    df["vendor"] = df["vendor"].astype(str).str.strip()

    df["no_po"] = df["po_dollars"].isna()
    df["amount_diff"] = (df["dollars"] - df["po_dollars"]).abs()
    df["amount_mismatch"] = df["amount_diff"] > AMOUNT_TOLERANCE
    df["slow_receiving"] = df["receiving_delay"] > MAX_RECEIVING_DELAY
    df["flagged"] = df[["no_po", "amount_mismatch", "slow_receiving"]].any(axis=1)
    return df


def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts (NaN becomes null)."""
    return json.loads(df.to_json(orient="records"))


def _n(n, default=5) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = default
    return max(1, min(n, 20))


def _vendor_available(df: pd.DataFrame) -> bool:
    return not (df["vendor"].nunique() == 1 and df["vendor"].iloc[0] == UNKNOWN_VENDOR)


# ---------------------------------------------------------------- tools

def summary_counts() -> dict:
    df = _invoices()
    total = len(df)
    return {
        "total_invoices": total,
        "rule_flagged": int(df["flagged"].sum()),
        "rule_flagged_pct": round(100 * float(df["flagged"].mean()), 1) if total else 0.0,
        "by_rule": {
            "amount_mismatch": int(df["amount_mismatch"].sum()),
            "slow_receiving": int(df["slow_receiving"].sum()),
            "no_matching_po": int(df["no_po"].sum()),
        },
        "total_freight": round(float(df["freight"].sum()), 2),
    }


def top_vendors_by_flags(n=5) -> object:
    df = _invoices()
    if not _vendor_available(df):
        return {"error": "Vendor names are not available in this database."}
    g = (
        df.groupby("vendor")
        .agg(invoices=("po_number", "size"), rule_flagged=("flagged", "sum"))
        .reset_index()
    )
    g["flag_rate_pct"] = (100 * g["rule_flagged"] / g["invoices"]).round(1)
    g = g.sort_values(["rule_flagged", "flag_rate_pct"], ascending=False).head(_n(n))
    return _records(g)


def vendor_freight_stats(vendor: str) -> dict:
    df = _invoices()
    if not _vendor_available(df):
        return {"error": "Vendor names are not available in this database."}
    vendor = str(vendor).strip()[:80]
    m = df[df["vendor"].str.contains(vendor, case=False, regex=False, na=False)]
    names = sorted(m["vendor"].unique())
    if m.empty:
        return {"error": f"No vendor matching '{vendor}'."}
    if len(names) > 1:
        return {"error": "Multiple vendors match, please be more specific.", "matches": names[:8]}
    dollars = float(m["dollars"].sum())
    return {
        "vendor": names[0],
        "invoices": int(len(m)),
        "total_freight": round(float(m["freight"].sum()), 2),
        "avg_freight": round(float(m["freight"].mean()), 2),
        "max_freight": round(float(m["freight"].max()), 2),
        "freight_pct_of_invoice_dollars": round(100 * float(m["freight"].sum()) / dollars, 2) if dollars else None,
    }


def invoices_with_rule(rule: str, n=5) -> object:
    df = _invoices()
    sort_by = {"amount_mismatch": "amount_diff", "slow_receiving": "receiving_delay", "no_po": "dollars"}
    if rule not in sort_by:
        return {"error": f"rule must be one of {sorted(sort_by)}"}
    m = df[df[rule]].sort_values(sort_by[rule], ascending=False, na_position="last").head(_n(n))
    cols = ["po_number", "vendor", "dollars", "po_dollars", "amount_diff", "receiving_delay"]
    return _records(m[cols].round(2)) if not m.empty else []


def highest_freight_invoices(n=5) -> object:
    df = _invoices()
    d = df[df["dollars"] > 0].copy()
    d["freight_pct_of_dollars"] = (100 * d["freight"] / d["dollars"]).round(2)
    d = d.sort_values("freight_pct_of_dollars", ascending=False).head(_n(n))
    return _records(d[["po_number", "vendor", "dollars", "freight", "freight_pct_of_dollars"]].round(2))


def monthly_freight(year=None) -> object:
    d = _invoices().copy()
    d["date"] = pd.to_datetime(d["invoice_date"], errors="coerce")
    d = d.dropna(subset=["date"])
    if year is not None:
        try:
            d = d[d["date"].dt.year == int(year)]
        except (TypeError, ValueError):
            return {"error": "year must be a number like 2016."}
    if d.empty:
        return {"error": "No invoices found for that period."}
    d["month"] = d["date"].dt.strftime("%Y-%m")
    g = (
        d.groupby("month")
        .agg(invoices=("po_number", "size"), total_freight=("freight", "sum"), total_dollars=("dollars", "sum"))
        .round(2)
        .reset_index()
    )
    return _records(g.tail(24))


# ------------------------------------------------- registry for the LLM

FUNCTIONS = {
    "summary_counts": summary_counts,
    "top_vendors_by_flags": top_vendors_by_flags,
    "vendor_freight_stats": vendor_freight_stats,
    "invoices_with_rule": invoices_with_rule,
    "highest_freight_invoices": highest_freight_invoices,
    "monthly_freight": monthly_freight,
}

_N = {"type": "integer", "description": "How many rows to return (1-20, default 5)."}


def _tool(name, description, properties=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
        },
    }


TOOL_SCHEMAS = [
    _tool("summary_counts",
          "Overall counts: total invoices, how many are rule-flagged, breakdown by rule, and total freight."),
    _tool("top_vendors_by_flags",
          "Vendors with the most rule-flagged invoices, with their flag rate.", {"n": _N}),
    _tool("vendor_freight_stats",
          "Freight statistics (total, average, max, % of invoice dollars) for one vendor. Accepts part of the vendor name.",
          {"vendor": {"type": "string", "description": "Vendor name or part of it."}}, ["vendor"]),
    _tool("invoices_with_rule",
          "List the worst invoices for one rule: amount_mismatch (invoice vs PO total differs by more than $5), "
          "slow_receiving (goods received more than 10 days after PO), or no_po (no matching purchase order).",
          {"rule": {"type": "string", "enum": ["amount_mismatch", "slow_receiving", "no_po"]}, "n": _N}, ["rule"]),
    _tool("highest_freight_invoices",
          "Invoices where freight is the largest percentage of the invoice dollars.", {"n": _N}),
    _tool("monthly_freight",
          "Invoice count, total freight and total dollars per month, optionally for one year.",
          {"year": {"type": "integer", "description": "Optional 4-digit year."}}),
]


def call_tool(name: str, args: dict):
    """Run one whitelisted tool. Never raises: errors come back as {'error': ...}."""
    fn = FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"Unknown tool '{name}'."}
    if not isinstance(args, dict):
        return {"error": "Tool arguments must be an object."}
    try:
        return fn(**args)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{name} failed: {e}"}