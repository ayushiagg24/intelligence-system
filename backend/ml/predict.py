"""Loads the trained models and combines them with the rule engine.

ASSUMPTIONS to check against your training code:
  * FREIGHT_FEATURES / freight model filename
  * the flag model was trained on FLAG_FEATURES (in this order) after StandardScaler
"""
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from backend.ml.po_lookup import get_po_totals
from backend.ml.rules import evaluate_rules
from backend.schemas import FactorContribution, InvoiceData, POTotals, PredictionResult

ROOT = Path(__file__).resolve().parents[2]   # notebooks/
FREIGHT_MODEL_PATH = ROOT / "freight_preprocessing" / "models" / "predict_freight_model.pkl"
FLAG_MODEL_PATH = ROOT / "invoice_flagging" / "models" / "predict_flag_invoice.pkl"
SCALER_PATH = ROOT / "invoice_flagging" / "models" / "scaler.pkl"

FLAG_FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
]
FREIGHT_FEATURES = ["Dollars"]          
FREIGHT_MODEL_FILE = "predict_freight_model.pkl"   
FLAG_MODEL_FILE = "predict_flag_invoice.pkl"
SCALER_FILE = "scaler.pkl"

FLAG_THRESHOLD = float(os.getenv("FLAG_THRESHOLD", "0.5"))


@lru_cache(maxsize=1)
def _models():
    return {
        "freight": joblib.load(FREIGHT_MODEL_PATH),
        "flag": joblib.load(FLAG_MODEL_PATH),
        "scaler": joblib.load(SCALER_PATH),
    }


def predict_freight(invoice: InvoiceData) -> float:
    X = pd.DataFrame([[invoice.invoice_dollars]], columns=FREIGHT_FEATURES)
    return float(_models()["freight"].predict(X)[0])


def _flag_row(invoice: InvoiceData, po: POTotals) -> pd.DataFrame:
    return pd.DataFrame(
        [[
            invoice.invoice_quantity,
            invoice.invoice_dollars,
            invoice.freight,
            po.total_item_quantity,
            po.total_item_dollars,
        ]],
        columns=FLAG_FEATURES,
    )


def predict_flag(invoice: InvoiceData, po: POTotals) -> tuple[float, list[FactorContribution]]:
    """Returns (probability of flag, top contributing features).

    Contribution is a simple heuristic: global feature importance x how unusual
    this invoice's value is (|z-score|). It is NOT SHAP; swap in SHAP later if you want.
    """
    m = _models()
    row = _flag_row(invoice, po)
    scaled = m["scaler"].transform(row)
    prob = float(m["flag"].predict_proba(scaled)[0, 1])

    importances = getattr(m["flag"], "feature_importances_", np.zeros(len(FLAG_FEATURES)))
    factors = [
        FactorContribution(
            feature=name,
            value=float(row.iloc[0][name]),
            z_score=float(scaled[0, i]),
            importance=float(importances[i]),
            score=float(importances[i] * abs(scaled[0, i])),
        )
        for i, name in enumerate(FLAG_FEATURES)
    ]
    factors.sort(key=lambda f: f.score, reverse=True)
    return prob, factors[:3]


def predict_invoice(invoice: InvoiceData, po: Optional[POTotals] = None) -> PredictionResult:
    po = po or get_po_totals(invoice.po_number)
    predicted_freight = predict_freight(invoice)
    rules = evaluate_rules(invoice, po)

    if po is None:
        # No PO to match against: the model can't run, and this is suspicious by itself.
        return PredictionResult(
            status="no_matching_po",
            predicted_freight=predicted_freight,
            freight_gap=invoice.freight - predicted_freight,
            flag=True,
            rules_fired=rules,
        )

    prob, factors = predict_flag(invoice, po)
    return PredictionResult(
        status="ok",
        predicted_freight=predicted_freight,
        freight_gap=invoice.freight - predicted_freight,
        flag=bool(rules) or prob >= FLAG_THRESHOLD,
        flag_probability=prob,
        rules_fired=rules,
        top_factors=factors,
        po_totals=po,
    )
