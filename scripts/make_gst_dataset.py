"""Generate the synthetic GST invoice set into data/gst/ (git-ignored).

Usage: uv run python scripts/make_gst_dataset.py [--per-template 12] [--errors 10]
"""

import argparse
from collections import Counter

from invoice2json.corpora.gst import DEFAULT_ROOT, save_invoice
from invoice2json.corpora.gst_synth.augment import scan_like
from invoice2json.corpora.gst_synth.generate import build_dataset
from invoice2json.corpora.gst_synth.render import html_to_image, render_html


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--per-template", type=int, default=12)
    ap.add_argument("--errors", type=int, default=10)
    args = ap.parse_args()

    invoices = build_dataset(args.seed, args.per_template, args.errors)
    for i, inv in enumerate(invoices):
        img = html_to_image(render_html(inv))
        save_invoice(inv, img, scan_like(img, seed=args.seed + i), root=DEFAULT_ROOT)
        print(f"[{i + 1}/{len(invoices)}] {inv.doc_id}")
    print("templates:", dict(Counter(i.template for i in invoices)))
    print("errors:", dict(Counter(i.error for i in invoices if i.error)))
    print(f"written to {DEFAULT_ROOT}")


if __name__ == "__main__":
    main()
