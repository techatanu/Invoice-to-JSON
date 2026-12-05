"""CORD v2 receipts (naver-clova-ix/cord-v2, CC BY 4.0) mapped onto ExtractedInvoice.

Mapping of CORD's gt_parse:
  menu[].nm / cnt / unitprice / price   -> line_items[].description / quantity / unit_price / amount
  menu[].sub (toppings, size notes)     -> dropped; they are not separate priced lines
  sub_total.subtotal_price              -> subtotal
  sub_total.tax_price                   -> tax
  sub_total.discount_price              -> discount (made positive)
  sub_total.service_price + othersvc_price -> other_charges
  total.total_price                     -> total
When an annotation holds a list of values (e.g. a total and its rounded form),
the first value is used.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from PIL import Image

from invoice2json.normalize import parse_amount, parse_quantity
from invoice2json.schema import ExtractedInvoice, LineItem

Split = Literal["train", "validation", "test"]
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "cord" / "data"


@dataclass
class CordSample:
    doc_id: str
    image: Image.Image
    gold: ExtractedInvoice


def _first(v):
    while isinstance(v, list):
        v = v[0] if v else None
    return v


def _amount(v) -> float | None:
    v = _first(v)
    if v is None:
        return None
    a = parse_amount(str(v), style="id")
    return None if a is None else float(a)


def _section(v) -> dict:
    if isinstance(v, dict):
        return v
    merged: dict = {}
    for part in v or []:
        if isinstance(part, dict):
            for k, val in part.items():
                merged.setdefault(k, val)
    return merged


def _line(item: dict) -> LineItem:
    name = item.get("nm")
    if isinstance(name, list):
        name = " ".join(str(n) for n in name)
    qty = parse_quantity(_first(item.get("cnt")))
    return LineItem(
        description=name,
        quantity=None if qty is None else float(qty),
        unit_price=_amount(item.get("unitprice")),
        amount=_amount(item.get("price")),
    )


def map_cord_parse(gt_parse: dict) -> ExtractedInvoice:
    menu = gt_parse.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    sub_total = _section(gt_parse.get("sub_total"))
    total = _section(gt_parse.get("total"))

    discount = _amount(sub_total.get("discount_price"))
    charges = [_amount(sub_total.get(k)) for k in ("service_price", "othersvc_price")]
    charges = [c for c in charges if c is not None]

    return ExtractedInvoice(
        line_items=[_line(it) for it in menu if isinstance(it, dict)],
        subtotal=_amount(sub_total.get("subtotal_price")),
        tax=_amount(sub_total.get("tax_price")),
        discount=None if discount is None else abs(discount),
        other_charges=sum(charges) if charges else None,
        total=_amount(total.get("total_price")),
    )


def _files(split: Split, root: Path) -> list[Path]:
    files = sorted(Path(root).glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no CORD {split} parquet in {root}; run scripts/download_cord.py")
    return files


def split_size(split: Split, root: Path = DEFAULT_ROOT) -> int:
    return sum(pq.ParquetFile(f).metadata.num_rows for f in _files(split, root))


def iter_split(split: Split, root: Path = DEFAULT_ROOT) -> Iterator[CordSample]:
    """Stream samples without loading the whole split into memory."""
    for f in _files(split, root):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=16,
                                                    columns=["image", "ground_truth"]):
            for image, gt in zip(batch.column("image").to_pylist(),
                                 batch.column("ground_truth").to_pylist(), strict=True):
                gt = json.loads(gt)
                yield CordSample(
                    doc_id=f"cord-{split}-{gt['meta']['image_id']}",
                    image=Image.open(io.BytesIO(image["bytes"])),
                    gold=map_cord_parse(gt["gt_parse"]),
                )
