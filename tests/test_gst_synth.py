from decimal import Decimal

import numpy as np
import pytest

from invoice2json.corpora.gst import iter_gst, save_invoice
from invoice2json.corpora.gst_synth.augment import scan_like
from invoice2json.corpora.gst_synth.generate import (
    ERROR_RULE,
    HELD_OUT,
    TEMPLATES,
    build_dataset,
    format_inr,
    make_invoice,
)
from invoice2json.corpora.gst_synth.render import html_to_image, render_html
from invoice2json.rules import validate

SEEDS = range(15)


@pytest.mark.parametrize(
    "value, want",
    [(123456.78, "1,23,456.78"), (1475, "1,475.00"), (999, "999.00"),
     (10000000, "1,00,00,000.00"), (0.5, "0.50"), (Decimal("-0.48"), "-0.48")],
)
def test_format_inr_uses_indian_grouping(value, want):
    assert format_inr(value) == want


@pytest.mark.parametrize("template", TEMPLATES)
def test_clean_invoices_pass_validation(template):
    for seed in SEEDS:
        inv = make_invoice(seed, template)
        report = validate(inv.gold)
        assert report.passed, (template, seed, report.failures)


@pytest.mark.parametrize("template", ["b2b_intra", "retail_b2c"])
def test_intra_state_templates_charge_equal_cgst_sgst_only(template):
    for seed in SEEDS:
        g = make_invoice(seed, template).gold
        assert g.cgst == g.sgst and g.cgst > 0
        assert g.igst is None


def test_inter_state_template_charges_igst_between_different_states():
    for seed in SEEDS:
        g = make_invoice(seed, "b2b_inter").gold
        assert g.igst > 0 and g.cgst is None and g.sgst is None
        assert g.supplier_gstin[:2] != g.buyer_gstin[:2]
        assert g.place_of_supply.startswith(g.buyer_gstin[:2])


def test_retail_receipts_have_no_buyer_gstin():
    assert all(make_invoice(s, "retail_b2c").gold.buyer_gstin is None for s in SEEDS)


@pytest.mark.parametrize("template", ["b2b_intra", "b2b_inter", "retail_b2c"])
def test_rounded_templates_print_whole_rupee_totals(template):
    for seed in SEEDS:
        g = make_invoice(seed, template).gold
        assert g.total == int(g.total)
        assert abs(g.round_off) <= 0.5


@pytest.mark.parametrize(
    "error, template",
    [("bad_line_sum", "b2b_inter"), ("line_math", "service"),
     ("cgst_sgst_mismatch", "b2b_intra"), ("bad_gstin", "retail_b2c"),
     ("bad_total", "b2b_intra")],
)
def test_each_injected_error_trips_exactly_its_rule(error, template):
    for seed in SEEDS:
        inv = make_invoice(seed, template, error=error)
        failed = {f.rule for f in validate(inv.gold).failures}
        assert failed == {ERROR_RULE[error]}, (seed, validate(inv.gold).failures)


def test_cgst_sgst_mismatch_cannot_be_put_on_an_igst_invoice():
    with pytest.raises(ValueError):
        make_invoice(1, "b2b_inter", error="cgst_sgst_mismatch")


def test_build_dataset_is_deterministic_and_balanced():
    a = build_dataset(seed=2026, per_template=12, n_errors=10)
    b = build_dataset(seed=2026, per_template=12, n_errors=10)
    assert [(i.doc_id, i.gold) for i in a] == [(i.doc_id, i.gold) for i in b]
    assert len(a) == 48
    assert len({i.doc_id for i in a}) == 48
    assert sum(i.error is not None for i in a) == 10
    assert {i.template for i in a} == set(TEMPLATES)
    assert HELD_OUT in TEMPLATES


def test_rendered_html_shows_the_gold_values():
    inv = make_invoice(3, "b2b_intra")
    html = render_html(inv)
    assert inv.gold.invoice_number in html
    assert inv.gold.supplier_gstin in html
    assert format_inr(inv.gold.total) in html
    assert inv.view["date"] in html


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_template_renders_to_an_image(template):
    img = html_to_image(render_html(make_invoice(0, template)))
    assert img.width > 500 and img.height > 500


def test_scan_like_is_deterministic_and_changes_the_image():
    clean = html_to_image(render_html(make_invoice(0, "retail_b2c")))
    a, params = scan_like(clean, seed=5)
    b, _ = scan_like(clean, seed=5)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert abs(params["angle"]) <= 4
    assert a.size != clean.size


def test_saved_invoices_load_back_with_gold_and_meta(tmp_path):
    invs = [make_invoice(1, "b2b_intra"), make_invoice(2, "service", error="bad_total")]
    for inv in invs:
        img = html_to_image(render_html(inv))
        save_invoice(inv, img, scan_like(img, seed=1), root=tmp_path)

    clean = {s.doc_id: s for s in iter_gst("clean", root=tmp_path)}
    scans = {s.doc_id: s for s in iter_gst("scan", root=tmp_path)}
    assert set(clean) == set(scans) == {i.doc_id for i in invs}
    for inv in invs:
        assert clean[inv.doc_id].gold == inv.gold
        assert clean[inv.doc_id].meta["error"] == inv.error
        assert clean[inv.doc_id].meta["template"] == inv.template
    assert clean[invs[1].doc_id].meta["expected_rule"] == "total"
