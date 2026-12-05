"""Field-level precision / recall / F1 and exact match on totals.

Counting rules, per document and field, after normalising both sides:
  gold and prediction equal          -> TP
  both present but different         -> FP and FN (a wrong claim and a miss)
  only gold present                  -> FN
  only prediction present            -> FP
  neither present                    -> nothing
Amounts of 0 count as absent, so `igst: 0` on an intra-state invoice is not a false positive.

Line items are paired with Hungarian matching on name similarity plus amount
agreement; each sub-field (description, quantity, ...) is then scored over the
pairs. Unpaired gold items count as FN, unpaired predicted items as FP.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
from scipy.optimize import linear_sum_assignment

from invoice2json.gstin import state_code_of
from invoice2json.normalize import norm_id, norm_text, parse_amount, parse_date
from invoice2json.schema import ExtractedInvoice, LineItem

LINE_PREFIX = "line_items."

FIELDS: dict[str, list[str]] = {
    "cord": [
        "subtotal", "tax", "discount", "other_charges", "total",
        "line_items.description", "line_items.quantity", "line_items.unit_price",
        "line_items.amount",
    ],
    "gst": [
        "invoice_number", "invoice_date", "supplier_gstin", "buyer_gstin", "place_of_supply",
        "subtotal", "cgst", "sgst", "igst", "round_off", "total",
        "line_items.description", "line_items.hsn_sac", "line_items.quantity",
        "line_items.unit_price", "line_items.amount",
    ],
}

_AMOUNT = {"subtotal", "discount", "other_charges", "cgst", "sgst", "igst", "tax",
           "round_off", "total", "quantity", "unit_price", "amount"}
_ID = {"invoice_number", "supplier_gstin", "buyer_gstin", "hsn_sac"}


@dataclass
class FieldCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: FieldCounts) -> FieldCounts:
        return FieldCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def support(self) -> int:
        return self.tp + self.fp + self.fn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def canon(name: str, value):
    """Comparable form of a field value, or None if absent."""
    if value is None or value == "":
        return None
    if name in _AMOUNT:
        amount = parse_amount(value)
        return None if amount is None or amount == 0 else amount
    if name in _ID:
        return norm_id(value) or None
    if name == "invoice_date":
        return parse_date(value) or norm_id(value)
    if name == "place_of_supply":
        return state_code_of(value) or norm_text(value) or None
    return norm_text(value) or None


def _count(gold, pred, counts: FieldCounts) -> None:
    if gold is None and pred is None:
        return
    if gold is None:
        counts.fp += 1
    elif pred is None:
        counts.fn += 1
    elif gold == pred:
        counts.tp += 1
    else:
        counts.fp += 1
        counts.fn += 1


def match_line_items(gold: Sequence[LineItem], pred: Sequence[LineItem]
                     ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pair gold and predicted items; returns (pairs, unmatched_gold, unmatched_pred)."""
    if not gold or not pred:
        return [], list(range(len(gold))), list(range(len(pred)))
    sim = np.zeros((len(gold), len(pred)))
    for i, g in enumerate(gold):
        g_name, g_amt = norm_text(g.description), canon("amount", g.amount)
        for j, p in enumerate(pred):
            sim[i, j] = SequenceMatcher(None, g_name, norm_text(p.description)).ratio()
            if g_amt is not None and g_amt == canon("amount", p.amount):
                sim[i, j] += 1.0
    rows, cols = linear_sum_assignment(-sim)
    pairs = list(zip(rows.tolist(), cols.tolist(), strict=True))
    return (pairs,
            sorted(set(range(len(gold))) - set(rows.tolist())),
            sorted(set(range(len(pred))) - set(cols.tolist())))


def score_document(gold: ExtractedInvoice, pred: ExtractedInvoice,
                   fields: Sequence[str]) -> dict[str, FieldCounts]:
    counts = {f: FieldCounts() for f in fields}

    for f in fields:
        if not f.startswith(LINE_PREFIX):
            _count(canon(f, getattr(gold, f)), canon(f, getattr(pred, f)), counts[f])

    line_fields = [f for f in fields if f.startswith(LINE_PREFIX)]
    if line_fields:
        pairs, lone_gold, lone_pred = match_line_items(gold.line_items, pred.line_items)
        for f in line_fields:
            sub = f[len(LINE_PREFIX):]

            def val(item: LineItem, sub=sub):
                return canon(sub, getattr(item, sub))

            for i, j in pairs:
                _count(val(gold.line_items[i]), val(pred.line_items[j]), counts[f])
            for i in lone_gold:
                _count(val(gold.line_items[i]), None, counts[f])
            for j in lone_pred:
                _count(None, val(pred.line_items[j]), counts[f])
    return counts


def aggregate(docs: Iterable[dict[str, FieldCounts]]) -> dict[str, FieldCounts]:
    total: dict[str, FieldCounts] = {}
    for doc in docs:
        for f, c in doc.items():
            total[f] = total.get(f, FieldCounts()) + c
    return total


def macro_f1(per_field: dict[str, FieldCounts]) -> float:
    """Mean F1 over fields that had anything to score."""
    scored = [c.f1 for c in per_field.values() if c.support]
    return sum(scored) / len(scored) if scored else 0.0


def total_exact_match(golds: Sequence[ExtractedInvoice],
                      preds: Sequence[ExtractedInvoice]) -> float | None:
    """Share of documents (with a gold total) whose predicted total is exactly right."""
    hits = n = 0
    for g, p in zip(golds, preds, strict=True):
        g_total = canon("total", g.total)
        if g_total is None:
            continue
        n += 1
        hits += g_total == canon("total", p.total)
    return hits / n if n else None
