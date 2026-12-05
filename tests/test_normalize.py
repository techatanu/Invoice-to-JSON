from decimal import Decimal

import pytest

from invoice2json.normalize import norm_id, norm_text, normalize_extracted, parse_amount, parse_date
from invoice2json.schema import ExtractedInvoice


@pytest.mark.parametrize(
    "raw, want",
    [
        ("₹1,23,456.78", "123456.78"),     # Indian lakh grouping
        ("Rs. 1,475.00", "1475.00"),
        ("INR 500", "500"),
        ("500/-", "500"),                   # Indian "rupees only" suffix
        ("1,475", "1475"),
        ("-0.48", "-0.48"),
        ("(0.48)", "-0.48"),                # accounting negative
        ("  12.5  ", "12.5"),
        (1475.3, "1475.3"),
        (20, "20"),
    ],
)
def test_parse_amount_indian_style(raw, want):
    assert parse_amount(raw) == Decimal(want)


@pytest.mark.parametrize(
    "raw, want",
    [
        ("60.000", "60000"),                # CORD: dot as thousands separator
        ("1.250.000", "1250000"),
        ("60,000", "60000"),
        ("Rp 25.000", "25000"),
        ("12.500,50", "12500.50"),          # comma as decimal separator
    ],
)
def test_parse_amount_indonesian_style(raw, want):
    assert parse_amount(raw, style="id") == Decimal(want)


@pytest.mark.parametrize("raw", [None, "", "abc", "Total", "-", "18%", "10.000%"])
def test_parse_amount_returns_none_for_non_amounts(raw):
    assert parse_amount(raw) is None


@pytest.mark.parametrize(
    "raw, style, want",
    [
        ("Total: ₹1,475.00", "in", "1475.00"),
        ("CGST @ 9% 112.50", "in", "112.50"),     # rate is not the amount
        ("TOTAL 47,499", "id", "47499"),          # CORD annotation quirks
        ("10% 4,818", "id", "4818"),
        ("Pb1 10% 7,000", "id", "7000"),
    ],
)
def test_parse_amount_takes_the_amount_out_of_labelled_text(raw, style, want):
    assert parse_amount(raw, style=style) == Decimal(want)


@pytest.mark.parametrize(
    "raw, want",
    [
        ("30/11/2026", "2026-11-30"),       # Indian invoices are day-first
        ("05/11/2026", "2026-11-05"),
        ("30-11-2026", "2026-11-30"),
        ("30.11.2026", "2026-11-30"),
        ("30/11/26", "2026-11-30"),
        ("2026-11-30", "2026-11-30"),
        ("30 Nov 2026", "2026-11-30"),
        ("30-Nov-2026", "2026-11-30"),
        ("30 November 2026", "2026-11-30"),
        ("November 30, 2026", "2026-11-30"),
    ],
)
def test_parse_date(raw, want):
    assert parse_date(raw) == want


@pytest.mark.parametrize("raw", [None, "", "31/02/2026", "not a date"])
def test_parse_date_returns_none_for_invalid(raw):
    assert parse_date(raw) is None


def test_norm_id_ignores_case_and_spaces():
    assert norm_id(" mh / 26-27 / 0042 ") == "MH/26-27/0042"


def test_norm_text_folds_case_whitespace_and_punctuation():
    assert norm_text("  Steel   BRACKET, (M8) ") == "steel bracket m8"


def test_normalize_extracted_fixes_date_and_gstin_and_keeps_unparseable_date():
    ex = ExtractedInvoice(invoice_date="30/11/2026", supplier_gstin="27aapfu 0939f1zv")
    out = normalize_extracted(ex)
    assert out.invoice_date == "2026-11-30"
    assert out.supplier_gstin == "27AAPFU0939F1ZV"

    bad = normalize_extracted(ExtractedInvoice(invoice_date="sometime"))
    assert bad.invoice_date == "sometime"  # left for the schema check to flag
