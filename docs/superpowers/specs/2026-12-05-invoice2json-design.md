# Invoice-to-JSON for Indian GST invoices — design + build plan

## Context
This is a portfolio / job-hunt project, so the repo itself is what you're showing: a README with a results table, a live demo link and a clean commit history.

**The problem.** Indian fintech and accounting tools need invoice fields pulled out and checked automatically:
- GSTIN
- invoice number and date
- line items
- CGST/SGST/IGST and the total

**What makes it different.** Several CORD receipt projects already exist. This one adds two things:
1. The Indian GST format, with a synthetic GST invoice set.
2. GST-specific validation (a real GSTIN checksum, the intra/inter-state tax rule, totals that add up), feeding a review queue.

**What it compares.** Three extraction approaches, run over the public CORD v2 benchmark and the Indian set:
- (a) OCR + rules
- (b) OCR + LLM
- (c) vision LLM

**What it measures.** Field-level P/R/F1, exact match on totals, % of documents passing validation, and latency and cost per 100 docs.

**Starting point.** The folder is empty and is not a git repo.
- Default `python3` is 3.15, which paddlepaddle and torch likely don't support. Python 3.11 is available, and so is `uv`.
- Tesseract 5.5.4 is installed with `eng` and `osd` only. That's fine for CORD (Latin script) and for English GST invoices.
- Docker is not installed.

## Decisions made with the user
- **Purpose:** portfolio / job hunt.
- **Structure:** Approach A. One package (`invoice2json/`) with shared steps, preprocess → Extractor → normalize → validate → review queue, and pluggable extractor classes. One eval CLI. FastAPI and Gradio both call the same package.
- **OCR:** Tesseract and PaddleOCR both, behind one `OCREngine` interface, both reported.

## Results matrix (each config is a row in the README table)
| Config | Notes |
|---|---|
| rules + Tesseract | approach (a) |
| rules + PaddleOCR | approach (a) |
| Gemini-text + Tesseract | approach (b) |
| Gemini-text + PaddleOCR | approach (b) |
| Gemini-vision | approach (c) |
| Donut off-the-shelf (`naver-clova-ix/donut-base-finetuned-cord-v2`) | CORD test only, no training |
| Preprocessing ablation, on/off | OCR configs only; reported even if it hurts on clean synthetic images |

Stretch goal: fine-tune Donut on CORD (Colab or MPS). If it can't run, it stays a clearly marked TODO.

## Calls I'm making (the user can override any of them)
- **Python and environment:** a Python 3.11 venv via `uv`, with `requires-python = ">=3.11,<3.13"`.
- **LLM:** Gemini Flash (free tier) for both (b) and (c), so the two differ only in their input. When writing the Gemini code I'll use the `gemini-api-dev` skill for the SDK and current model IDs, not memory.
- **UI:** Gradio, deployed on HF Spaces.
- **Rendering synthetic invoices:** HTML/Jinja2 templates turned into images by Playwright (Chromium). This needs no system libraries.
- **Review queue storage:** SQLite (one file, no server).
- **CORD images:** never committed. A download script fetches them into `data/`, which is gitignored. The README credits CORD under CC BY 4.0.

## Things the brief implies (needed for honest numbers)
1. **Separate scoring per dataset.** CORD has no GSTIN, invoice number or (usually) date.
   - CORD fields: line items (name, qty, price), subtotal, tax, total.
   - GST fields: all of the above plus supplier/buyer GSTIN, invoice no., date, CGST, SGST, IGST and round-off.
   - P/R/F1 and the validation pass rate are reported separately per dataset. On CORD only the line-sum and total rules apply. The two datasets are never pooled into one number.
2. **Normalize before scoring.**
   - Amounts become Decimal. This handles the Indonesian `60.000`, the Indian `1,23,456.78` and the `₹` / `Rs.` prefixes.
   - Dates become ISO.
   - Text gets whitespace and case folding.
   - Line items are matched with Hungarian matching (scipy) on name similarity plus price.
   - TP / FP / FN are defined in code and unit-tested on hand-computed examples.
3. **The GSTIN check has five parts:**
   - a 2-digit state code from the valid list
   - a PAN pattern (5 letters, 4 digits, 1 letter)
   - an entity character
   - `Z` in the 14th position
   - a mod-36 check digit
4. **Intra- vs inter-state.** Intra-state means the supplier's GSTIN state code equals the place-of-supply / buyer state, and then CGST must equal SGST and IGST must be 0. Otherwise IGST applies and CGST and SGST must be 0. All money rules allow a ±₹1 tolerance and an explicit round-off line.
5. **Avoiding leakage.** Rules for approach (a) are tuned only on CORD train/dev and the development GST templates. One GST template is held out entirely and the CORD test split is never looked at. Results are reported on CORD test and on the held-out template.
6. **Honest latency and cost.**
   - Latency is timed per stage and excludes backoff sleeps.
   - Token counts come from the API's `usage_metadata`.
   - Cost is reported as $0 actual (free tier) plus a paid-price equivalent, using pricing checked at eval time and stored with the date it was checked.
   - Gemini responses are cached on disk, keyed by (model, prompt, image hash), so re-runs are free and resumable.
   - Rate limits are discovered by running, with backoff. None are hard-coded.
7. **Two schema levels.** `ExtractedInvoice` is lenient: all fields optional, flat, plain number and string types. It doubles as Gemini's `response_schema`. `Invoice` is strict and validated. A failed validation produces a review-queue entry with reasons; it never raises.

## Layout
```
invoice2json/
  schema.py        # LineItem, ExtractedInvoice (lenient), Invoice (strict)
  gstin.py         # state codes, PAN pattern, checksum compute/verify, generator
  rules.py         # validation rules -> list[Failure(reason, field)]
  review_queue.py  # SQLite queue: add, list, resolve
  normalize.py     # amounts, dates, text
  preprocess.py    # deskew, denoise, threshold (toggleable)
  ocr/             # base.py (OCREngine, Token w/ bbox), tesseract.py, paddle.py
  extractors/      # base.py (Extractor.extract(img)->ExtractedInvoice), rules.py, llm_text.py, llm_vision.py, donut.py
  llm/gemini.py    # client, disk cache, backoff, usage logging
  pipeline.py      # preprocess -> extract -> normalize -> validate -> queue
  eval/            # metrics.py, run.py (CLI), report.py (results.md + CSV)
  corpora/         # cord.py (HF loader + mapping), gst_synth/ (generator, templates/, augment.py)
                   # (inside the package so it doesn't shadow HF `datasets`)
api/main.py        # FastAPI
app/gradio_app.py  # demo (+ HF Space files: requirements.txt, packages.txt)
tests/
scripts/download_cord.py, scripts/make_gst_dataset.py
docs/superpowers/specs/2026-12-05-invoice2json-design.md
```

## Build chunks
After each chunk: run pytest, `git add -A`, show `git status --short`, then STOP with the ready-to-commit message and wait for "done".

**0. Scaffold**
- You run `! git init`.
- Create the uv 3.11 venv and `pyproject.toml` (ruff, pytest), plus `.gitignore` covering `data/`, `.env`, `cache/`, `*.db` and `outputs/`.
- Add `.env.example` with `GEMINI_API_KEY=`.
- Write a README skeleton with the CC BY 4.0 credit and an empty results table.
- Copy this design into `docs/superpowers/specs/`.
- Test: an empty pytest run passes.

**1. Schema, GSTIN and rules (TDD)**
- GSTIN check digit: write tests first, using known-valid GSTINs plus mutated invalid ones.
- Rule tests:
  - line-sum vs subtotal
  - CGST == SGST for intra-state
  - IGST-only for inter-state
  - subtotal + tax + round-off == total
  - the tolerance edge cases
- Review queue: add / list / resolve, using SQLite.

**2. Normalization and metrics (TDD)**
- Amount, date and text normalizers.
- Hungarian line-item matching.
- Per-field P/R/F1 and exact match on totals, tested against hand-computed fixtures.

**3. CORD loader**
- `scripts/download_cord.py` fetches `naver-clova-ix/cord-v2` into `data/cord`.
- `invoice2json/corpora/cord.py` maps `gt_parse` to the shared schema: `menu` → line items, `sub_total.subtotal_price` / `tax_price`, `total.total_price`.
- Test: a mapping test on 2–3 real samples, plus a count check of 800/100/100.

**4. Synthetic GST generator**
- Data: Faker `en_IN`, valid GSTINs, real state codes.
- Four Jinja2 layouts:
  - B2B intra-state
  - B2B inter-state (IGST)
  - retail B2C
  - service invoice
- One of the four layouts is held out.
- Look up the current GST rate slabs at build time; they were restructured in 2025.
- Size: 40–60 invoices, with ground-truth JSON written at generation time.
- About 20% get injected, labeled errors (bad sum, CGST≠SGST, bad GSTIN checksum).
- Scan-like variants via `augment.py`: rotation, blur, noise, perspective, shadow.
- **Manual TODO for you:** print about 10 invoices, photograph them, and save each as `data/gst/photos/<id>.jpg`. Each photo reuses its source invoice's ground truth.

**5. Preprocessing**
- OpenCV deskew (minAreaRect on the text mask), fastNlMeans denoise, adaptive threshold, each one toggleable.
- Test: a synthetic image rotated 5° is recovered to within ±1°.

**6. OCR engines**
- Tesseract via `pytesseract.image_to_data` and PaddleOCR, both behind `OCREngine`, returning tokens with boxes grouped into lines.
- Test: smoke tests on a rendered synthetic invoice, checking that the invoice number shows up in the OCR text.

**7. Approach (a), the rules extractor**
- Keyword anchors (`GSTIN`, `Invoice No`, `CGST`, `Total`, ...), regexes, and a row heuristic for line items.
- Tuned only on CORD train/dev and the development templates.

**8. Gemini client plus approaches (b) and (c)**
- Write the Gemini code using the `gemini-api-dev` skill.
- (b) sends the OCR text and gets JSON back via `response_schema`. (c) sends the image and gets JSON back.
- Disk cache, backoff and usage logging.
- Test: unit tests with a mocked client, plus one live smoke call if `GEMINI_API_KEY` is set.

**9. Eval harness**
- Command: `python -m invoice2json.eval.run --config <name> --dataset cord-test|gst`.
- Writes predictions to `outputs/<config>/<dataset>.jsonl`, plus `metrics.csv` and `results.md`.
- Covers the latency, cost, preprocessing-ablation and off-the-shelf Donut rows.
- Run the full matrix. Gemini calls run once and are cached.

**10. FastAPI**
- `POST /extract` (file + approach) returns the invoice, the validation failures and the queue status.
- `GET /review` lists the queue. `POST /review/{id}` stores a corrected invoice and resolves the entry.
- Test: TestClient tests.

**11. Gradio demo and HF Space**
- Tabs for extract and for the review queue.
- The Space runs Tesseract + Gemini only (`packages.txt: tesseract-ocr`), with the key stored as a Space secret and a per-session request cap.
- You deploy it to the Space.

**12. Write-up**
- Fill the README results table only from `outputs/` metrics.
- Error analysis: the worst fields per approach, plus failure screenshots.
- Architecture diagram and demo GIF.
- No AI attribution anywhere.

**Stretch:** a Donut fine-tuning notebook for Colab. If it isn't run, it's marked TODO.

## Verification
- `uv run pytest`: unit tests for GSTIN, rules, normalizers, metrics, CORD mapping, preprocessing, API, plus mocked-Gemini tests.
- End to end, run `uv run python -m invoice2json.eval.run --config all --dataset gst`, then `--dataset cord-test`, and check that `results.md` has every row with no NaN values.
- Review-queue check: each invoice with an injected error must reach the review queue. Report the validator's recall on the injected errors.
- Run the API with `uv run uvicorn api.main:app` and curl an invoice. Run the demo with `uv run python app/gradio_app.py`, then check it in the browser.
- Every number in the README must trace to a file in `outputs/`. Anything not run (Donut fine-tune, photos not yet taken) is marked TODO.
