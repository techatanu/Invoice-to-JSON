"""Validation: strict schema + cross-field GST rules.

`validate` never raises. It returns every problem it finds so a failing invoice
can go to the review queue with the reasons attached.

Rules (rule code -> what it checks):
  schema          fields parse into the strict `Invoice` (dates, amounts, GSTIN format + checksum)
  required        fields the profile needs are present
  line_items_sum  line amounts add up to the subtotal
  line_item_math  quantity x unit price = line amount               (gst profile)
  tax_split       intra-state: CGST = SGST, no IGST; inter-state: IGST only  (gst profile)
  total           subtotal + tax + other charges - discount + round-off = total

Money comparisons allow `tol` (default Rs 1) for rounding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from pydantic import ValidationError

from invoice2json.gstin import STATE_CODES, state_code_of
from invoice2json.schema import ExtractedInvoice, Invoice

Profile = Literal["gst", "cord"]

REQUIRED: dict[str, tuple[str, ...]] = {
    "gst": ("invoice_number", "invoice_date", "supplier_gstin", "line_items", "total"),
    "cord": ("line_items", "total"),
}


@dataclass(frozen=True)
class Failure:
    rule: str
    field: str | None
    message: str


@dataclass
class ValidationReport:
    failures: list[Failure] = field(default_factory=list)
    invoice: Invoice | None = None

    @property
    def passed(self) -> bool:
        return not self.failures


def _d(v: float | None) -> Decimal | None:
    return None if v is None else Decimal(str(v))


def _d0(v: float | None) -> Decimal:
    return Decimal(0) if v is None else Decimal(str(v))


def _schema(ex: ExtractedInvoice) -> tuple[Invoice | None, list[Failure]]:
    try:
        return Invoice.model_validate(ex.model_dump()), []
    except ValidationError as e:
        return None, [
            Failure("schema", ".".join(str(p) for p in err["loc"]), err["msg"])
            for err in e.errors()
        ]


def _required(ex: ExtractedInvoice, profile: Profile) -> list[Failure]:
    return [
        Failure("required", name, f"{name} is missing")
        for name in REQUIRED[profile]
        if getattr(ex, name) in (None, "", [])
    ]


def _line_amount(item) -> Decimal | None:
    if item.amount is not None:
        return _d(item.amount)
    if item.quantity is not None and item.unit_price is not None:
        return _d(item.quantity) * _d(item.unit_price)
    return None


def _line_items_sum(ex: ExtractedInvoice, tol: Decimal) -> list[Failure]:
    if not ex.line_items or ex.subtotal is None:
        return []
    amounts = [_line_amount(item) for item in ex.line_items]
    missing = [i for i, a in enumerate(amounts) if a is None]
    if missing:
        return [Failure("line_items_sum", "line_items",
                        f"line(s) {missing} have no amount, cannot check subtotal")]
    total = sum(amounts, Decimal(0))
    subtotal = _d(ex.subtotal)
    if abs(total - subtotal) > tol:
        return [Failure("line_items_sum", "subtotal",
                        f"line items add up to {total}, subtotal says {subtotal}")]
    return []


def _line_item_math(ex: ExtractedInvoice, tol: Decimal) -> list[Failure]:
    failures = []
    for i, item in enumerate(ex.line_items):
        if None in (item.quantity, item.unit_price, item.amount):
            continue
        expected = _d(item.quantity) * _d(item.unit_price)
        if abs(expected - _d(item.amount)) > tol:
            failures.append(Failure(
                "line_item_math", f"line_items.{i}.amount",
                f"{item.quantity} x {item.unit_price} = {expected}, line says {item.amount}"))
    return failures


def _gstin_state(gstin: str | None) -> str | None:
    code = (gstin or "").strip()[:2]
    return code if code in STATE_CODES else None


def _tax_split(ex: ExtractedInvoice, tol: Decimal) -> list[Failure]:
    cgst, sgst, igst = _d0(ex.cgst), _d0(ex.sgst), _d0(ex.igst)
    supplier = _gstin_state(ex.supplier_gstin)
    buyer = state_code_of(ex.place_of_supply) or _gstin_state(ex.buyer_gstin)

    def fail(msg: str) -> list[Failure]:
        return [Failure("tax_split", "cgst/sgst/igst", msg)]

    if supplier and buyer:
        if supplier == buyer:
            if igst > 0:
                return fail(f"IGST {igst} charged on an intra-state supply ({supplier})")
            if abs(cgst - sgst) > tol:
                return fail(f"intra-state supply but CGST {cgst} != SGST {sgst}")
        elif cgst > 0 or sgst > 0:
            return fail(f"CGST/SGST charged on an inter-state supply ({supplier} -> {buyer})")
        return []

    # Supply type unknown: only checks that hold either way.
    if igst > 0 and (cgst > 0 or sgst > 0):
        return fail("both IGST and CGST/SGST charged")
    if abs(cgst - sgst) > tol:
        return fail(f"CGST {cgst} != SGST {sgst}")
    return []


def _total(ex: ExtractedInvoice, tol: Decimal) -> list[Failure]:
    if ex.total is None or ex.subtotal is None:
        return []
    if any(v is not None for v in (ex.cgst, ex.sgst, ex.igst)):
        tax = _d0(ex.cgst) + _d0(ex.sgst) + _d0(ex.igst)
    else:
        tax = _d0(ex.tax)
    computed = (_d(ex.subtotal) + tax + _d0(ex.other_charges) - _d0(ex.discount)
                + _d0(ex.round_off))
    total = _d(ex.total)
    if abs(computed - total) > tol:
        return [Failure("total", "total", f"computed {computed}, invoice says {total}")]
    return []


def validate(ex: ExtractedInvoice, profile: Profile = "gst",
             tol: Decimal = Decimal("1.00")) -> ValidationReport:
    invoice, failures = _schema(ex)
    failures += _required(ex, profile)
    failures += _line_items_sum(ex, tol)
    if profile == "gst":
        failures += _line_item_math(ex, tol)
        failures += _tax_split(ex, tol)
    failures += _total(ex, tol)
    return ValidationReport(failures=failures, invoice=invoice)
