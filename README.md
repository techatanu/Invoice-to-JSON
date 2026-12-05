# invoice2json

Pulls structured fields out of Indian GST invoices: GSTIN, invoice number, date, line items, CGST/SGST/IGST and the total. Then it checks them. Anything that fails a check goes to a review queue instead of passing through silently.

Three extraction approaches are measured against each other on the same documents:

| | Approach |
|---|---|
| (a) | OCR (Tesseract / PaddleOCR) + hand-written rules |
| (b) | OCR + an LLM (Gemini) that fills a JSON schema |
| (c) | A vision LLM (Gemini) reading the image directly |

Each extracted invoice is validated with a Pydantic schema plus GST rules:

- line items add up to the subtotal
- for intra-state invoices, CGST equals SGST (and IGST is zero); for inter-state invoices, only IGST is charged
- subtotal + tax + round-off equals the total
- each GSTIN has a valid state code, PAN pattern and mod-36 check digit

> Status: work in progress. Sections marked TODO are not built yet.

## Results

TODO: filled only from real runs (`outputs/`). No number appears here until it has been measured.

| Config | Dataset | Field F1 (macro) | Total exact match | % passing validation | Latency / 100 docs | Cost / 100 docs |
|---|---|---|---|---|---|---|
| rules + Tesseract | CORD test | TODO | TODO | TODO | TODO | TODO |
| rules + PaddleOCR | CORD test | TODO | TODO | TODO | TODO | TODO |
| Gemini-text + Tesseract | CORD test | TODO | TODO | TODO | TODO | TODO |
| Gemini-text + PaddleOCR | CORD test | TODO | TODO | TODO | TODO | TODO |
| Gemini-vision | CORD test | TODO | TODO | TODO | TODO | TODO |
| Donut (off-the-shelf CORD checkpoint) | CORD test | TODO | TODO | TODO | TODO | TODO |

CORD and the GST set are scored separately and never pooled, because CORD receipts carry no GSTIN, invoice number or GST split.

## Data

- **CORD v2** ([naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)): 1,000 Indonesian receipts (800 train / 100 dev / 100 test). Licensed CC BY 4.0. Park et al., *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*, 2019. Downloaded by a script; not stored in this repo.
- **Synthetic GST invoices**: 40–60 invoices generated from HTML templates with fake data (Faker `en_IN`, generated GSTINs with valid check digits). No real person's or company's invoice is used. Some invoices contain deliberate errors, so the review queue can be scored on catching them. TODO

## Setup

Requires Python 3.11 (paddlepaddle and torch don't ship wheels for newer versions yet) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then add your GEMINI_API_KEY
uv run pytest
```

Tesseract must be installed separately (`brew install tesseract` on macOS, `apt install tesseract-ocr` on Debian/Ubuntu).

Download CORD v2 (about 2.3 GB of parquet files, into the git-ignored `data/cord/`):

```bash
uv run python scripts/download_cord.py
```

If the download fails with a TLS or "CAS client" error (some proxies and sandboxes block the Hugging Face Xet backend or the macOS keychain), retry over plain HTTPS with the system CA bundle:

```bash
HF_HUB_DISABLE_XET=1 SSL_CERT_FILE=/etc/ssl/cert.pem uv run python scripts/download_cord.py
```

## Project layout

```
invoice2json/   core package: schema, GSTIN, rules, preprocessing, OCR, extractors, eval
api/            FastAPI service
app/            Gradio demo
scripts/        dataset download / generation
tests/
docs/           design notes
```

## License

Code: MIT. CORD v2 data: CC BY 4.0 (see above).
