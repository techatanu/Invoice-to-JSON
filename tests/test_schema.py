from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from invoice2json.schema import ExtractedInvoice, Invoice, LineItem


def test_extracted_invoice_accepts_all_fields_missing():
    ex = ExtractedInvoice()
    assert ex.line_items == []
    assert ex.total is None


def test_invoice_converts_float_amounts_to_exact_decimals():
    inv = Invoice.model_validate({"total": 0.1, "subtotal": 1475.3})
    assert inv.total == Decimal("0.1")
    assert inv.subtotal == Decimal("1475.3")


def test_invoice_parses_iso_date():
    assert Invoice.model_validate({"invoice_date": "2026-11-30"}).invoice_date == date(2026, 11, 30)


def test_invoice_rejects_bad_gstin_checksum():
    with pytest.raises(ValidationError) as e:
        Invoice.model_validate({"supplier_gstin": "27AAPFU0939F1ZW"})
    assert e.value.errors()[0]["loc"] == ("supplier_gstin",)


def test_invoice_normalises_valid_gstin_to_uppercase():
    inv = Invoice.model_validate({"buyer_gstin": "27aapfu0939f1zv"})
    assert inv.buyer_gstin == "27AAPFU0939F1ZV"


def test_invoice_rejects_negative_total():
    with pytest.raises(ValidationError):
        Invoice.model_validate({"total": -5})


def test_invoice_allows_negative_round_off():
    assert Invoice.model_validate({"round_off": -0.4}).round_off == Decimal("-0.4")


def test_invoice_round_trips_from_extracted():
    ex = ExtractedInvoice(
        invoice_number="INV-1",
        line_items=[LineItem(description="Pen", quantity=2, unit_price=10, amount=20)],
        total=20,
    )
    inv = Invoice.model_validate(ex.model_dump())
    assert inv.line_items[0].amount == Decimal("20")
    assert inv.invoice_number == "INV-1"
