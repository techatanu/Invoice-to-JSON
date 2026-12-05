"""Turn raw extracted strings into comparable values (amounts, dates, ids, text)."""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Literal

from invoice2json.schema import ExtractedInvoice

AmountStyle = Literal["in", "id"]

_CURRENCY = re.compile(r"(?i)(₹|rs\.?|inr|rp\.?|idr|\$)")
_AMOUNT_SHAPE = re.compile(r"^\(?-?\(?[\d.,]*\d[\d.,]*\)?$")
_NUMBER_TOKEN = re.compile(r"\(?-?[\d.,]*\d[\d.,]*\)?")
_PERCENT = re.compile(r"\d+(?:[.,]\d+)?\s*%")

# Day-first, because Indian invoices write 05/11/2026 for 5 November.
# Two-digit-year formats come first: %Y would happily read "26" as year 0026.
_DATE_FORMATS = [
    "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%Y-%m-%d", "%Y/%m/%d",
    "%d %b %Y", "%d-%b-%Y", "%d %B %Y", "%d-%B-%Y", "%d %b, %Y", "%d %B, %Y",
    "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y",
]


def parse_amount(raw: str | float | int | Decimal | None,
                 style: AmountStyle = "in") -> Decimal | None:
    """Parse a money string.

    style="in": commas are grouping (1,23,456.78), dot is the decimal point.
    style="id": Indonesian receipts (CORD) group with dots or commas (60.000,
    1.250.000, 60,000); a separator followed by only 1-2 digits is the decimal point.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float, Decimal)):
        return Decimal(str(raw))

    s = _CURRENCY.sub("", raw)
    s = re.sub(r"/-\s*$", "", s)  # "500/-"
    s = _PERCENT.sub(" ", s)      # "CGST @ 9% 112.50": the rate is not the amount
    compact = re.sub(r"\s+", "", s)
    if _AMOUNT_SHAPE.match(compact):
        s = compact
    else:  # labelled text like "Total: 1,475.00": take the last number in it
        tokens = _NUMBER_TOKEN.findall(s)
        if not tokens:
            return None
        s = tokens[-1]
    negative = "-" in s or (s.startswith("(") and s.endswith(")"))
    s = s.strip("()-")

    if style == "in":
        s = s.replace(",", "")
    else:
        m = re.search(r"[.,](\d{1,2})$", s)
        if m:
            s = re.sub(r"[.,]", "", s[: m.start()]) + "." + m.group(1)
        else:
            s = re.sub(r"[.,]", "", s)

    try:
        value = Decimal(s)
    except InvalidOperation:
        return None
    return -value if negative else value


def parse_quantity(raw: str | float | int | None) -> Decimal | None:
    """Parse a quantity like "2", "x2", "2 X", "1.000X", "0.264X" (kg) or "*1 Pcs".

    Quantities are small, so a single "." or "," is always a decimal point here
    ("1.000X" is one item, not a thousand).
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float, Decimal)):
        return Decimal(str(raw))
    s = re.sub(r"[^\d.,]", "", raw).strip(".,").replace(",", ".")
    if not any(ch.isdigit() for ch in s):
        return None
    whole, _, rest = s.partition(".")
    try:
        return Decimal(f"{whole}.{rest.replace('.', '')}" if rest else whole)
    except InvalidOperation:
        return None


def parse_date(raw: str | None) -> str | None:
    """Return an ISO date (YYYY-MM-DD), or None if it can't be read."""
    if not raw:
        return None
    s = " ".join(raw.split())
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def norm_id(s: str | None) -> str:
    """Identifiers (invoice no., GSTIN, HSN): uppercase, no whitespace."""
    return re.sub(r"\s+", "", s or "").upper()


def norm_text(s: str | None) -> str:
    """Free text (item names): casefold, punctuation to spaces, single spaces."""
    return " ".join(re.sub(r"[^\w]+", " ", (s or "").casefold()).split())


def normalize_extracted(ex: ExtractedInvoice) -> ExtractedInvoice:
    """Normalise fields an extractor may return in loose form.

    Dates that can't be parsed are kept as-is so the schema check reports them.
    """
    updates = {}
    if ex.invoice_date:
        updates["invoice_date"] = parse_date(ex.invoice_date) or ex.invoice_date
    for name in ("supplier_gstin", "buyer_gstin"):
        value = getattr(ex, name)
        if value:
            updates[name] = norm_id(value)
    return ex.model_copy(update=updates)
