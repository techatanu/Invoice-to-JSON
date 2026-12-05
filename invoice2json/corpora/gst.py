"""The synthetic GST invoice set on disk.

Layout under data/gst/ (git-ignored, rebuilt by scripts/make_gst_dataset.py):
  labels/<doc_id>.json   gold invoice + meta (template, held_out, error, expected_rule, scan params)
  clean/<doc_id>.png     clean render
  scan/<doc_id>.jpg      the same page made to look like a phone photo / scan
  photo/<doc_id>.jpg     real photos of printed pages (added by hand; optional)
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from invoice2json.corpora.gst_synth.generate import HELD_OUT, SynthInvoice
from invoice2json.schema import ExtractedInvoice

Condition = Literal["clean", "scan", "photo"]
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "gst"


@dataclass
class GstSample:
    doc_id: str
    image: Image.Image
    gold: ExtractedInvoice
    meta: dict


def save_invoice(inv: SynthInvoice, image: Image.Image,
                 scan: tuple[Image.Image, dict] | None = None,
                 root: Path = DEFAULT_ROOT) -> None:
    root = Path(root)
    for sub in ("labels", "clean", "scan"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    image.save(root / "clean" / f"{inv.doc_id}.png")
    scan_params = None
    if scan is not None:
        scan_img, scan_params = scan
        scan_img.save(root / "scan" / f"{inv.doc_id}.jpg", quality=95)
    label = {
        "doc_id": inv.doc_id,
        "template": inv.template,
        "held_out": inv.template == HELD_OUT,
        "error": inv.error,
        "expected_rule": inv.expected_rule,
        "scan_params": scan_params,
        "gold": inv.gold.model_dump(),
    }
    (root / "labels" / f"{inv.doc_id}.json").write_text(json.dumps(label, indent=2))


def _image_path(root: Path, condition: Condition, doc_id: str) -> Path | None:
    if condition == "clean":
        candidates = [root / "clean" / f"{doc_id}.png"]
    elif condition == "scan":
        candidates = [root / "scan" / f"{doc_id}.jpg"]
    else:
        candidates = [root / "photo" / f"{doc_id}{ext}" for ext in (".jpg", ".jpeg", ".png")]
    return next((p for p in candidates if p.exists()), None)


def iter_gst(condition: Condition = "clean", root: Path = DEFAULT_ROOT) -> Iterator[GstSample]:
    """Yield every labelled invoice that has an image for this condition."""
    root = Path(root)
    for label_path in sorted((root / "labels").glob("*.json")):
        label = json.loads(label_path.read_text())
        path = _image_path(root, condition, label["doc_id"])
        if path is None:
            continue
        gold = ExtractedInvoice.model_validate(label.pop("gold"))
        with Image.open(path) as im:
            image = im.convert("RGB")
        yield GstSample(doc_id=label["doc_id"], image=image, gold=gold, meta=label)
