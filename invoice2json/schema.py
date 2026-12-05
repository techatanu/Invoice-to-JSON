"""Two levels of invoice schema.

`ExtractedInvoice` is what an extractor returns: every field optional, plain
float/str types, flat enough to serve as an LLM structured-output schema.

`Invoice` is the strict version: exact Decimal amounts, real dates and checked
GSTINs. `rules.validate` builds it from an `ExtractedInvoice`; failures are
reported, never raised to the caller.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, Field, field_validator

from invoice2json.gstin import gstin_problems


class LineItem(BaseModel):
    description: str | None = None
    hsn_sac: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class ExtractedInvoice(BaseModel):
    invoice_number: str | None = None
    invoice_date: str | None = None
    supplier_gstin: str | None = None
    buyer_gstin: str | None = None
    place_of_supply: str | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float | None = None
    discount: float | None = None
    other_charges: float | None = None
    cgst: float | None = None
    sgst: float | None = None
    igst: float | None = None
    tax: float | None = None
    round_off: float | None = None
    total: float | None = None


# Pydantic converts floats to Decimal via their shortest repr, so 0.1 -> Decimal("0.1").
Money = Decimal
NonNegMoney = Annotated[Decimal, Field(ge=0)]


class StrictLineItem(BaseModel):
    description: str | None = None
    hsn_sac: str | None = None
    quantity: Money | None = None
    unit_price: NonNegMoney | None = None
    amount: Money | None = None


class Invoice(BaseModel):
    invoice_number: str | None = None
    invoice_date: date | None = None
    supplier_gstin: str | None = None
    buyer_gstin: str | None = None
    place_of_supply: str | None = None
    line_items: list[StrictLineItem] = Field(default_factory=list)
    subtotal: NonNegMoney | None = None
    discount: NonNegMoney | None = None
    other_charges: NonNegMoney | None = None
    cgst: NonNegMoney | None = None
    sgst: NonNegMoney | None = None
    igst: NonNegMoney | None = None
    tax: NonNegMoney | None = None
    round_off: Money | None = None
    total: NonNegMoney | None = None

    @field_validator("supplier_gstin", "buyer_gstin")
    @classmethod
    def _check_gstin(cls, v: str | None) -> str | None:
        if v is None:
            return None
        problems = gstin_problems(v)
        if problems:
            raise ValueError(f"invalid GSTIN ({', '.join(problems)})")
        return v.strip().upper()
