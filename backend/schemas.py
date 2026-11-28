"""Pydantic models shared by the extractor, ML layer, explainer and API."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class InvoiceData(BaseModel):
    """Fields that actually appear on an invoice (what the LLM extractor returns)."""
    po_number: int
    invoice_quantity: float = Field(ge=0)
    invoice_dollars: float = Field(ge=0)
    freight: float = Field(ge=0)
    vendor_name: Optional[str] = None
    invoice_date: Optional[str] = None


class POTotals(BaseModel):
    """Aggregates looked up from the purchases table by PONumber."""
    total_item_quantity: float
    total_item_dollars: float
    avg_receiving_delay: Optional[float] = None
    total_brands: Optional[int] = None


class FactorContribution(BaseModel):
    feature: str
    value: float
    z_score: float     
    importance: float      
    score: float           


class PredictionResult(BaseModel):
    status: Literal["ok", "no_matching_po"]
    predicted_freight: float
    freight_gap: float                  
    flag: bool
    flag_probability: Optional[float] = None
    rules_fired: list[str] = []
    top_factors: list[FactorContribution] = []
    po_totals: Optional[POTotals] = None


class ExplanationResponse(BaseModel):
    explanation: str
    facts_used: list[str]
    source: Literal["llm", "fallback"]
