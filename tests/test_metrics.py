import pytest

from invoice2json.eval.metrics import (
    FieldCounts,
    aggregate,
    macro_f1,
    score_document,
    total_exact_match,
)
from invoice2json.schema import ExtractedInvoice, LineItem


def test_scalar_fields_count_right_wrong_missing_and_extra():
    gold = ExtractedInvoice(invoice_number="A1", subtotal=90, total=100, invoice_date="2026-11-30")
    pred = ExtractedInvoice(invoice_number="a 1", subtotal=80, total=100.0, cgst=5)
    counts = score_document(gold, pred,
                            ["invoice_number", "subtotal", "total", "cgst", "invoice_date", "sgst"])

    assert counts["invoice_number"] == FieldCounts(tp=1, fp=0, fn=0)  # case/space-insensitive
    assert counts["total"] == FieldCounts(tp=1, fp=0, fn=0)
    assert counts["subtotal"] == FieldCounts(tp=0, fp=1, fn=1)        # wrong value
    assert counts["cgst"] == FieldCounts(tp=0, fp=1, fn=0)            # predicted, not in gold
    assert counts["invoice_date"] == FieldCounts(tp=0, fp=0, fn=1)    # missed
    assert counts["sgst"] == FieldCounts(tp=0, fp=0, fn=0)            # absent in both


def test_zero_amount_counts_as_absent():
    counts = score_document(ExtractedInvoice(cgst=50), ExtractedInvoice(cgst=50, igst=0), ["igst"])
    assert counts["igst"] == FieldCounts()


def test_dates_compare_after_normalisation():
    counts = score_document(ExtractedInvoice(invoice_date="2026-11-30"),
                            ExtractedInvoice(invoice_date="30/11/2026"), ["invoice_date"])
    assert counts["invoice_date"] == FieldCounts(tp=1)


def test_place_of_supply_compares_by_state_code():
    counts = score_document(ExtractedInvoice(place_of_supply="29-Karnataka"),
                            ExtractedInvoice(place_of_supply="Karnataka"), ["place_of_supply"])
    assert counts["place_of_supply"] == FieldCounts(tp=1)


LINE_FIELDS = ["line_items.description", "line_items.quantity", "line_items.amount"]


def test_line_items_are_matched_regardless_of_order():
    gold = ExtractedInvoice(line_items=[
        LineItem(description="Pen", quantity=2, amount=20),
        LineItem(description="Notebook", quantity=1, amount=50),
    ])
    pred = ExtractedInvoice(line_items=[
        LineItem(description="NOTEBOOK", quantity=1, amount=50),
        LineItem(description="Pen", quantity=2, amount=25),
    ])
    counts = score_document(gold, pred, LINE_FIELDS)
    assert counts["line_items.description"] == FieldCounts(tp=2)
    assert counts["line_items.quantity"] == FieldCounts(tp=2)
    assert counts["line_items.amount"] == FieldCounts(tp=1, fp=1, fn=1)


def test_extra_and_missing_line_items():
    gold = ExtractedInvoice(line_items=[
        LineItem(description="Pen", quantity=2, amount=20),
        LineItem(description="Stapler", quantity=1, amount=120),
    ])
    pred = ExtractedInvoice(line_items=[
        LineItem(description="Pen", quantity=2, amount=20),
        LineItem(description="Pen", quantity=2, amount=20),
        LineItem(description="Pen", quantity=2, amount=20),
    ])
    counts = score_document(gold, pred, LINE_FIELDS)
    # one pred Pen matches gold Pen; another is paired with Stapler (all wrong);
    # the third is unmatched (all FP).
    assert counts["line_items.description"] == FieldCounts(tp=1, fp=2, fn=1)
    assert counts["line_items.amount"] == FieldCounts(tp=1, fp=2, fn=1)


def test_no_predicted_items_is_all_false_negatives():
    gold = ExtractedInvoice(line_items=[LineItem(description="Pen", quantity=2, amount=20)])
    counts = score_document(gold, ExtractedInvoice(), LINE_FIELDS)
    assert counts["line_items.amount"] == FieldCounts(fn=1)


def test_precision_recall_f1():
    c = FieldCounts(tp=3, fp=1, fn=2)
    assert c.precision == pytest.approx(0.75)
    assert c.recall == pytest.approx(0.6)
    assert c.f1 == pytest.approx(2 * 0.75 * 0.6 / 1.35)


def test_scores_are_zero_not_errors_when_nothing_predicted():
    c = FieldCounts(fn=4)
    assert (c.precision, c.recall, c.f1) == (0.0, 0.0, 0.0)


def test_aggregate_sums_counts_per_field_across_documents():
    docs = [{"total": FieldCounts(tp=1)}, {"total": FieldCounts(fp=1, fn=1)}]
    assert aggregate(docs)["total"] == FieldCounts(tp=1, fp=1, fn=1)


def test_macro_f1_skips_fields_with_no_support():
    per_field = {
        "total": FieldCounts(tp=1),                 # f1 = 1.0
        "subtotal": FieldCounts(tp=1, fp=1, fn=1),  # f1 = 0.5
        "igst": FieldCounts(),                      # nothing to score
    }
    assert macro_f1(per_field) == pytest.approx(0.75)


def test_total_exact_match_only_counts_documents_with_a_gold_total():
    golds = [ExtractedInvoice(total=100), ExtractedInvoice(total=200), ExtractedInvoice()]
    preds = [ExtractedInvoice(total=100.0), ExtractedInvoice(total=199), ExtractedInvoice(total=5)]
    assert total_exact_match(golds, preds) == pytest.approx(0.5)
