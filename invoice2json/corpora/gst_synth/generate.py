"""Synthetic Indian GST invoices with fake data and exact ground truth.

Every value on the page comes from here, so the gold JSON is exactly what is
printed. Invoices with an injected error print the wrong value on purpose; the
gold keeps that printed value (it's what an extractor should read) and
`ERROR_RULE` names the validation rule that ought to catch it.

GST rates follow the 2025 structure: 5% and 18% (40% only for luxury and
harmful goods, which are not used here). HSN/SAC codes are plausible
illustrations, not tax advice.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from faker import Faker
from num2words import num2words

from invoice2json.gstin import STATE_CODES, generate_gstin
from invoice2json.schema import ExtractedInvoice, LineItem

TEMPLATES = ("b2b_intra", "b2b_inter", "retail_b2c", "service")
HELD_OUT = "service"  # never used while writing rules for the OCR+rules extractor

ERROR_RULE = {
    "bad_line_sum": "line_items_sum",
    "line_math": "line_item_math",
    "cgst_sgst_mismatch": "tax_split",
    "bad_gstin": "schema",
    "bad_total": "total",
}

CITIES = {
    "27": ["Mumbai", "Pune", "Nagpur", "Nashik"],
    "29": ["Bengaluru", "Mysuru", "Hubballi"],
    "33": ["Chennai", "Coimbatore", "Madurai"],
    "07": ["New Delhi"],
    "24": ["Ahmedabad", "Surat", "Vadodara"],
    "19": ["Kolkata", "Howrah", "Durgapur"],
    "36": ["Hyderabad", "Warangal"],
    "09": ["Lucknow", "Noida", "Kanpur"],
    "08": ["Jaipur", "Udaipur"],
    "32": ["Kochi", "Thiruvananthapuram"],
}

# (description, HSN/SAC, unit price range in Rs, quantity range, quantity step)
GOODS_18 = [
    ("Laser printer toner cartridge", "8443", (1800, 4500), (1, 10), 1),
    ("Cat6 LAN cable, 305 m box", "8544", (6000, 9500), (1, 4), 1),
    ("Office chair, mesh back", "9401", (4500, 9000), (1, 12), 1),
    ("SS hex bolt M10 x 50 (box of 100)", "7318", (600, 1200), (2, 25), 1),
    ("Brass ball valve 1 inch", "8481", (350, 900), (5, 40), 1),
    ("LED panel light 18W", "9405", (450, 900), (5, 60), 1),
    ("Wireless keyboard and mouse set", "8471", (1100, 2400), (1, 15), 1),
    ("PVC conduit pipe 25 mm (3 m)", "3917", (90, 180), (10, 120), 1),
    ("A4 copier paper, 500 sheets", "4802", (240, 380), (5, 50), 1),
]
GOODS_5 = [
    ("Assam CTC tea, 1 kg", "0902", (280, 450), (5, 60), 1),
    ("Roasted coffee beans, 1 kg", "0901", (650, 1100), (2, 30), 1),
    ("Turmeric powder, 500 g", "0910", (90, 160), (10, 100), 1),
    ("Basmati rice, 25 kg bag (packaged)", "1006", (1900, 3200), (1, 20), 1),
    ("Packaged namkeen, 400 g", "2106", (70, 140), (10, 150), 1),
]
RETAIL_18 = [
    ("NOTEBOOK A5 200PG", None, (60, 140), (1, 6), 1),
    ("GEL PEN BLUE PK10", None, (90, 180), (1, 4), 1),
    ("USB-C CABLE 1M", None, (199, 499), (1, 2), 1),
    ("AA BATTERY PK4", None, (120, 220), (1, 3), 1),
    ("SHAMPOO 340ML", None, (180, 360), (1, 2), 1),
    ("TOOTHPASTE 150G", None, (85, 140), (1, 3), 1),
]
RETAIL_5 = [
    ("TEA PREMIUM 250G", None, (110, 180), (1, 3), 1),
    ("SUGAR 1KG PKD", None, (45, 60), (1, 4), 1),
    ("ATTA 5KG PKD", None, (220, 320), (1, 2), 1),
    ("BISCUITS 200G", None, (30, 60), (1, 6), 1),
    ("PANEER 200G", None, (80, 110), (1, 3), 1),
    ("TOOR DAL 1KG PKD", None, (140, 190), (1, 3), 1),
]
SERVICES_18 = [
    ("ERP implementation consulting (hours)", "998313", (1500, 4000), (8, 60), 0.5),
    ("Website maintenance, monthly retainer", "998314", (15000, 45000), (1, 1), 1),
    ("Cloud hosting management", "998315", (8000, 30000), (1, 3), 1),
    ("Digital marketing campaign management", "998361", (20000, 80000), (1, 1), 1),
    ("Accounting and bookkeeping services", "998222", (6000, 25000), (1, 3), 1),
    ("Annual maintenance contract, CCTV system", "998719", (12000, 40000), (1, 1), 1),
    ("UI/UX design sprint (hours)", "998391", (1200, 3500), (10, 40), 0.5),
]

_D2 = Decimal("0.01")
_DATE_FORMATS = {
    "b2b_intra": "%d/%m/%Y",
    "b2b_inter": "%d-%b-%Y",
    "retail_b2c": "%d.%m.%Y",
    "service": "%B %d, %Y",
}


@dataclass
class SynthInvoice:
    doc_id: str
    template: str
    error: str | None
    gold: ExtractedInvoice
    view: dict = field(default_factory=dict)  # strings exactly as printed

    @property
    def expected_rule(self) -> str | None:
        return ERROR_RULE.get(self.error) if self.error else None


def _money(x) -> Decimal:
    return Decimal(str(x)).quantize(_D2, rounding=ROUND_HALF_UP)


def format_inr(value) -> str:
    """Indian digit grouping: 1,23,456.78."""
    d = _money(value)
    sign = "-" if d < 0 else ""
    whole, frac = f"{abs(d):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{sign}{whole}.{frac}"


def _fmt_qty(q: Decimal) -> str:
    return str(int(q)) if q == int(q) else f"{q.normalize()}"


def _amount_in_words(total: Decimal) -> str:
    rupees = int(total)
    paise = int((total - rupees) * 100)
    words = f"Rupees {num2words(rupees, lang='en_IN').title()}"
    if paise:
        words += f" and {num2words(paise, lang='en_IN').title()} Paise"
    return words.replace(",", "") + " Only"


def _party(rng: random.Random, fake: Faker, state: str, company: bool = True) -> dict:
    city = rng.choice(CITIES[state])
    return {
        "name": fake.company() if company else fake.name(),
        "street": fake.street_address(),
        "city": city,
        "state": STATE_CODES[state],
        "state_code": state,
        "pincode": fake.postcode(),
        "phone": fake.phone_number(),
        "email": fake.company_email(),
        "gstin": generate_gstin(rng, state),
    }


def _invoice_number(rng: random.Random, template: str, d: date) -> str:
    start = d.year if d.month >= 4 else d.year - 1  # Indian financial year starts in April
    fy = f"{start % 100}-{start % 100 + 1}"
    n = rng.randint(1, 9999)
    return {
        "b2b_intra": f"INV/{fy}/{n:04d}",
        "b2b_inter": f"GST-{n:04d}/{fy}",
        "retail_b2c": f"R-{rng.randint(100000, 999999)}",
        "service": f"SRV/{d.year % 100}/{n:04d}",
    }[template]


def _lines(rng: random.Random, catalogue: list, n: int) -> list[dict]:
    lines = []
    for desc, code, (lo, hi), (qlo, qhi), step in rng.sample(catalogue, n):
        price = _money(rng.uniform(lo, hi))
        if step == 1:
            qty = Decimal(rng.randint(qlo, qhi))
        else:
            qty = Decimal(rng.randint(int(qlo / step), int(qhi / step))) * Decimal(str(step))
        lines.append({"description": desc, "code": code, "qty": qty, "price": price,
                      "amount": _money(qty * price)})
    return lines


def make_invoice(seed: int, template: str, error: str | None = None) -> SynthInvoice:
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template}")
    if error is not None and error not in ERROR_RULE:
        raise ValueError(f"unknown error {error}")

    rng = random.Random(f"{template}:{seed}")
    fake = Faker("en_IN")
    fake.seed_instance(rng.randint(0, 2**31))

    supplier_state = rng.choice(list(CITIES))
    if template == "b2b_inter":
        intra = False
    elif template == "service":
        intra = rng.random() < 0.5
    else:
        intra = True
    if error == "cgst_sgst_mismatch" and not intra:
        raise ValueError("cgst_sgst_mismatch needs an intra-state (CGST+SGST) invoice")

    buyer_state = supplier_state if intra else rng.choice(
        [s for s in CITIES if s != supplier_state])
    supplier = _party(rng, fake, supplier_state)
    buyer = (_party(rng, fake, buyer_state, company=False) if template == "retail_b2c"
             else _party(rng, fake, buyer_state))

    inv_date = date(2026, 4, 1) + timedelta(days=rng.randint(0, 243))

    if template == "service":
        rate, catalogue = 18, SERVICES_18
    elif template == "retail_b2c":
        rate, catalogue = rng.choice([(5, RETAIL_5), (18, RETAIL_18)])
    else:
        rate, catalogue = (18, GOODS_18) if rng.random() < 0.7 else (5, GOODS_5)
    lines = _lines(rng, catalogue, rng.randint(2, min(6, len(catalogue))))

    if error == "line_math":
        victim = rng.choice(lines)
        # off by 5-30% of the line (at least Rs 10), so it never goes negative
        shift = max(Decimal(10), _money(victim["amount"] * Decimal(str(rng.uniform(0.05, 0.3)))))
        victim["amount"] += shift if rng.random() < 0.5 or victim["amount"] <= 2 * shift else -shift

    subtotal = sum((ln["amount"] for ln in lines), Decimal(0))
    if error == "bad_line_sum":
        subtotal += _money(rng.choice([-1, 1]) * rng.uniform(50, 500))

    cgst = sgst = igst = None
    if intra:
        cgst = sgst = _money(subtotal * rate / 200)
        if error == "cgst_sgst_mismatch":
            sgst = cgst + _money(rng.uniform(5, 50))
        tax = cgst + sgst
    else:
        igst = _money(subtotal * rate / 100)
        tax = igst

    grand = subtotal + tax
    if template == "service":
        round_off, total = None, grand
    else:
        total = grand.quantize(Decimal(1), rounding=ROUND_HALF_UP)
        round_off = total - grand
    if error == "bad_total":
        total += _money(rng.choice([-1, 1]) * rng.uniform(100, 1000))

    supplier_gstin = supplier["gstin"]
    if error == "bad_gstin":
        wrong = rng.choice([c for c in "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
                            if c != supplier_gstin[-1]])
        supplier_gstin = supplier_gstin[:-1] + wrong
        supplier["gstin"] = supplier_gstin

    is_b2c = template == "retail_b2c"
    place_of_supply = None if is_b2c else f"{buyer_state}-{STATE_CODES[buyer_state]}"
    invoice_number = _invoice_number(rng, template, inv_date)

    gold = ExtractedInvoice(
        invoice_number=invoice_number,
        invoice_date=inv_date.isoformat(),
        supplier_gstin=supplier_gstin,
        buyer_gstin=None if is_b2c else buyer["gstin"],
        place_of_supply=place_of_supply,
        line_items=[
            LineItem(description=ln["description"], hsn_sac=ln["code"],
                     quantity=float(ln["qty"]), unit_price=float(ln["price"]),
                     amount=float(ln["amount"]))
            for ln in lines
        ],
        subtotal=float(subtotal),
        cgst=None if cgst is None else float(cgst),
        sgst=None if sgst is None else float(sgst),
        igst=None if igst is None else float(igst),
        round_off=None if round_off is None else float(round_off),
        total=float(total),
    )

    half = f"{rate / 2:g}"
    tax_rows = ([(f"CGST @ {half}%", format_inr(cgst)), (f"SGST @ {half}%", format_inr(sgst))]
                if intra else [(f"IGST @ {rate}%", format_inr(igst))])
    view = {
        "supplier": supplier,
        "buyer": buyer,
        "invoice_number": invoice_number,
        "date": inv_date.strftime(_DATE_FORMATS[template]),
        "time": f"{rng.randint(9, 21):02d}:{rng.randint(0, 59):02d}",
        "due_date": (inv_date + timedelta(days=15)).strftime(_DATE_FORMATS[template]),
        "place_of_supply": place_of_supply,
        "rate": rate,
        "intra": intra,
        "lines": [
            {"sno": i, "description": ln["description"], "code": ln["code"] or "",
             "qty": _fmt_qty(ln["qty"]), "price": format_inr(ln["price"]),
             "amount": format_inr(ln["amount"])}
            for i, ln in enumerate(lines, 1)
        ],
        "subtotal": format_inr(subtotal),
        "tax_rows": tax_rows,
        "tax_total": format_inr(tax),
        "round_off": None if round_off is None else format_inr(round_off),
        "total": format_inr(total),
        "amount_words": _amount_in_words(total),
        "bank": {
            "name": rng.choice(["State Bank of India", "HDFC Bank", "ICICI Bank",
                                "Axis Bank", "Canara Bank"]),
            "account": "".join(rng.choice("0123456789") for _ in range(12)),
            "ifsc": "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(4))
                    + "0" + "".join(rng.choice("0123456789") for _ in range(6)),
        },
        "cashier": fake.first_name(),
    }
    doc_id = f"gst-{template}-{seed:03d}" + (f"-{error}" if error else "")
    return SynthInvoice(doc_id=doc_id, template=template, error=error, gold=gold, view=view)


def build_dataset(seed: int = 2026, per_template: int = 12,
                  n_errors: int = 10) -> list[SynthInvoice]:
    """per_template invoices of each layout; n_errors of them carry one injected error."""
    rng = random.Random(seed)
    slots = [(t, i) for t in TEMPLATES for i in range(per_template)]
    errors = [list(ERROR_RULE)[k % len(ERROR_RULE)] for k in range(n_errors)]
    assignment: dict[tuple[str, int], str] = {}
    for err in errors:
        while True:
            slot = rng.choice(slots)
            if slot in assignment:
                continue
            if err == "cgst_sgst_mismatch" and slot[0] in ("b2b_inter", "service"):
                continue  # service can be inter-state; keep the choice certain
            assignment[slot] = err
            break
    return [make_invoice(seed * 1000 + i, t, assignment.get((t, i))) for t, i in slots]
