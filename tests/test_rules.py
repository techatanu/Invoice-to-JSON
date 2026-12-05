from invoice2json.rules import validate
from invoice2json.schema import ExtractedInvoice, LineItem

SUPPLIER_MH = "27AAPFU0939F1ZV"  # Maharashtra (27)


def intra_invoice(**overrides) -> ExtractedInvoice:
    """Maharashtra -> Maharashtra, 18% GST on 1250.00, hand-checked:
    2 x 500 + 1 x 250 = 1250; CGST 9% = 112.50; SGST 9% = 112.50; total 1475.00
    """
    data = dict(
        invoice_number="MH/26-27/0042",
        invoice_date="2026-11-30",
        supplier_gstin=SUPPLIER_MH,
        place_of_supply="27-Maharashtra",
        line_items=[
            LineItem(description="Steel bracket", quantity=2, unit_price=500, amount=1000),
            LineItem(description="Fitting charge", quantity=1, unit_price=250, amount=250),
        ],
        subtotal=1250,
        cgst=112.50,
        sgst=112.50,
        total=1475,
    )
    data.update(overrides)
    return ExtractedInvoice(**data)


def rules_failed(report) -> set[str]:
    return {f.rule for f in report.failures}


def test_consistent_intra_state_invoice_passes():
    report = validate(intra_invoice())
    assert report.passed, report.failures
    assert report.failures == []


def test_line_items_not_adding_up_to_subtotal_fails():
    report = validate(intra_invoice(subtotal=1260, total=1485))
    assert not report.passed
    assert "line_items_sum" in rules_failed(report)


def test_rounding_difference_within_one_rupee_is_tolerated():
    report = validate(intra_invoice(subtotal=1250.50, total=1475.50))
    assert "line_items_sum" not in rules_failed(report)


def test_difference_just_over_one_rupee_fails():
    report = validate(intra_invoice(subtotal=1251.01, total=1476.01))
    assert "line_items_sum" in rules_failed(report)


def test_missing_line_amount_falls_back_to_quantity_times_price():
    items = [
        LineItem(description="Steel bracket", quantity=2, unit_price=500),
        LineItem(description="Fitting charge", quantity=1, unit_price=250, amount=250),
    ]
    assert validate(intra_invoice(line_items=items)).passed


def test_line_with_no_amount_and_no_price_fails_line_sum():
    items = [
        LineItem(description="Steel bracket"),
        LineItem(description="Fitting charge", quantity=1, unit_price=250, amount=250),
    ]
    assert "line_items_sum" in rules_failed(validate(intra_invoice(line_items=items)))


def test_line_amount_disagreeing_with_quantity_times_price_fails():
    items = [
        LineItem(description="Steel bracket", quantity=2, unit_price=500, amount=900),
        LineItem(description="Fitting charge", quantity=1, unit_price=250, amount=250),
    ]
    report = validate(intra_invoice(line_items=items, subtotal=1150, cgst=103.5, sgst=103.5,
                                    total=1357))
    assert rules_failed(report) == {"line_item_math"}


def test_intra_state_with_unequal_cgst_sgst_fails():
    report = validate(intra_invoice(cgst=112.50, sgst=100, total=1462.50))
    assert rules_failed(report) == {"tax_split"}


def test_intra_state_charging_igst_fails():
    report = validate(intra_invoice(cgst=None, sgst=None, igst=225))
    assert "tax_split" in rules_failed(report)


def test_inter_state_with_igst_only_passes():
    report = validate(intra_invoice(place_of_supply="29-Karnataka", cgst=None, sgst=None,
                                    igst=225))
    assert report.passed, report.failures


def test_inter_state_charging_cgst_sgst_fails():
    report = validate(intra_invoice(place_of_supply="Karnataka"))
    assert rules_failed(report) == {"tax_split"}


def test_buyer_gstin_state_used_when_place_of_supply_missing():
    report = validate(intra_invoice(place_of_supply=None, buyer_gstin="33GSPTN0231G1ZM"))
    assert rules_failed(report) == {"tax_split"}  # MH -> TN is inter-state


def test_unknown_supply_type_still_rejects_mixed_igst_and_cgst():
    report = validate(intra_invoice(place_of_supply=None, igst=10, total=1485))
    assert "tax_split" in rules_failed(report)


def test_unknown_supply_type_still_rejects_unequal_cgst_sgst():
    report = validate(intra_invoice(place_of_supply=None, sgst=100, total=1462.50))
    assert rules_failed(report) == {"tax_split"}


def test_total_not_matching_subtotal_plus_tax_fails():
    report = validate(intra_invoice(total=1500))
    assert rules_failed(report) == {"total"}


def test_round_off_line_is_counted_in_total():
    # 1250.40 + 112.54 + 112.54 = 1475.48, rounded off -0.48 to 1475.00
    items = [LineItem(description="Panel", quantity=1, unit_price=1250.40, amount=1250.40)]
    report = validate(intra_invoice(line_items=items, subtotal=1250.40, cgst=112.54,
                                    sgst=112.54, round_off=-0.48, total=1475))
    assert report.passed, report.failures


def test_total_uses_tax_field_when_no_gst_split_given():
    report = validate(
        ExtractedInvoice(line_items=[LineItem(description="Nasi goreng", amount=50000)],
                         subtotal=50000, tax=5000, total=55000),
        profile="cord",
    )
    assert report.passed, report.failures


def test_discount_and_other_charges_are_counted_in_total():
    report = validate(
        ExtractedInvoice(line_items=[LineItem(description="Kopi", amount=30000)],
                         subtotal=30000, tax=3000, other_charges=1500, discount=4500,
                         total=30000),
        profile="cord",
    )
    assert report.passed, report.failures


def test_bad_gstin_checksum_is_reported_against_its_field():
    report = validate(intra_invoice(supplier_gstin="27AAPFU0939F1ZW"))
    schema_fields = {f.field for f in report.failures if f.rule == "schema"}
    assert schema_fields == {"supplier_gstin"}


def test_gst_profile_requires_invoice_number_date_supplier_gstin_and_total():
    report = validate(intra_invoice(invoice_number=None, invoice_date=None,
                                    supplier_gstin=None, total=None))
    required = {f.field for f in report.failures if f.rule == "required"}
    assert required == {"invoice_number", "invoice_date", "supplier_gstin", "total"}


def test_cord_profile_does_not_require_gst_fields():
    report = validate(
        ExtractedInvoice(line_items=[LineItem(description="Teh", amount=8000)],
                         subtotal=8000, total=8000),
        profile="cord",
    )
    assert report.passed, report.failures


def test_empty_extraction_fails_without_raising():
    report = validate(ExtractedInvoice())
    assert not report.passed
    assert "required" in rules_failed(report)
