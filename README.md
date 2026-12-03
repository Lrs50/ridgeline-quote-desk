# Ridgeline Quote Desk

## Repository

https://github.com/Lrs50/ridgeline-quote-desk

## How to Run

Prerequisites: [uv](https://docs.astral.sh/uv/) and a `.env` file in the repo root:

```
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.1-flash-lite
```

```bash
make install                 # uv sync

# pipeline: ingest -> extract -> match, from scratch, for every RFQ in data/rfqs
make run                     # writes outputs/<rfq_id>.json (the deliverables)

# evaluation against data/answer_key
make eval                    # every RFQ with a key + totals -> evaluation/results.json
make eval RFQ=03             # one RFQ, line-by-line comparison (also RFQ=rfq_06_messy)

# single stages, to inspect intermediate results (artifacts/)
make ingest  FILE=data/rfqs/rfq_03_tricounty.xlsx
make extract FILE=data/rfqs/rfq_06_messy.txt
make match   FILE=data/rfqs/rfq_06_messy.txt

# quality
make lint                    # ruff check + format check
make test                    # offline tests (Gemini mocked)
make test-live               # also the tests that call the real Gemini API
make all                     # lint, test, run, eval
```

## Approach

**Ingestion** (`ridgeline/ingestion.py`). PDF, XLSX and TXT files are read deterministically with pdfplumber and openpyxl. Only images go to Gemini for OCR. Every file becomes `{rfq_id, source_file, content[]}`, and each content item keeps its location (`page 2`, `sheet RFQ`, `full text`). That lets every later value be traced back to its source.

**Extraction** (`ridgeline/extraction.py`). Gemini turns the text into a clean request using a JSON schema at temperature 0. The request holds only the customer's information:
- quantity and unit
- the part numbers they wrote
- a clean description
- flags for thread changes, references to other lines, vague or missing quantities

Code then checks the LLM output:
- `as_written` must be a verbatim quote found at `source_location`, otherwise the line gets `source_not_found`
- the customer must exist in `customers.csv`
- RL numbers are taken from the text by regex
- lines are renumbered by code

Extraction never guesses from the catalog.

**Matching** (`ridgeline/matching.py`). A waterfall, from strongest to weakest evidence:
1. **Direct**: an RL number that exists in `products.csv`.
2. **Cross reference**: a competitor part looked up in `cross_reference.csv`. A competitor part that maps to two RL parts gets `cross_reference_conflict`. A cross reference that carries a caution note gets `cross_reference_caution`.
3. **Description**: BM25 over the catalog, accepted only if the score is at least 0.8 and clearly separated from the runner-up.
4. **LLM**: one batched Gemini call per RFQ picks among the BM25 candidates only. It can never invent a part.
5. **No match**: `not_carried` or `unknown_part_number`.

After the match, discontinued parts follow `replaced_by` (`discontinued_replaced`). Quantities are converted to the catalog unit, for example 300 EA becomes 3 boxes of 100. A rounded, assumed or incompatible unit is flagged.

**The decision that matters most: any doubt means review.** Sending a client an uncertain quote hurts more than asking a human to check it. So there are two separate signals:
- `confidence` says how sure we are of the *part*.
- `needs_review = confidence < 0.8 OR any blocking flag` covers the whole *quote line*: part, quantity and unit.

Every blocking flag has a human-readable reason (`REVIEW_REASONS`), and that reason is written in the line's note. LLM picks are capped below the threshold, so they always reach a human.

**Model**:
- Provider: Google Gemini, `gemini-3.1-flash-lite` through the Gemini Developer API (`google-genai`, API key), temperature 0, structured JSON output.
- Region: global. The API-key endpoint does not offer a region choice; Google routes the request.

## Evaluation

`evaluation/evaluate.py` is the only code that reads `data/answer_key`. It runs the full pipeline fresh, pairs our lines with the key by position, prints a line-by-line table, and writes `evaluation/results.json`.

| Metric | How it is computed |
|---|---|
| `extraction_accuracy` | Lines where **both** quantity and unit equal the key, divided by expected lines. Missing or extra lines count as wrong. |
| `match_precision` | A *prediction* is a line with a part and confidence ≥ threshold. Precision = correct predictions ÷ all predictions. A part predicted where the key expects none is a false positive. |
| `match_recall` | Correct predictions ÷ lines where the key expects a part. A right part that went to review does not count as recalled. |
| `additional_metrics` | Customer and line-count accuracy, part accuracy regardless of confidence, match-method and key-flag accuracy, review rate and review reasons, outcome counts, and precision/recall at 0.5 / 0.8 / 0.9. |

Current results (rfq_01–03, 19 lines): extraction 1.00, precision 1.00, recall 0.94.

**Threshold: 0.8.** False positives are the expensive error, because a wrong part reaches the client. We found no false positives at 0.5, 0.8 or 0.9.
- At 0.9, recall drops to 0.82 because correct matches scoring between 0.8 and 0.9 get pushed to review.
- At 0.5, recall is 1.00, but only because LLM picks pass without a human check, which the motto forbids.

0.8 is the lowest threshold that still sends every LLM pick to review. Beyond the threshold, blocking flags also force review: 26% of rfq_01–03 lines go to review.

**Growing the evaluation set**:
- Hand-label rfq_04–06, the messy files that have no key yet. Today `make eval RFQ=04` shows automatic checks only: provenance, customer found, review count.
- Every reviewer correction in production is a labeled example. Store it as a new answer-key line.
- Add one RFQ for each new format, customer quirk or failure we see, and re-run `make eval` before every prompt or threshold change.
- Track precision first. A drop in precision blocks a release; a drop in recall only means more reviews.

## Production

```mermaid
flowchart LR
    A[Email / upload portal] --> Q[(Job queue)]
    Q --> I[Ingest<br/>pdf/xlsx/txt + OCR]
    I --> E[Extract<br/>Gemini + verify]
    E --> M[Match<br/>waterfall]
    C[(Catalog + cross refs)] --> M
    M --> D{needs_review?}
    D -- no --> P[Quote draft<br/>to sales rep]
    D -- yes --> R[Review UI<br/>reasons + provenance]
    R --> P
    R -- corrections --> K[(Labeled set<br/>+ new cross refs)]
    K --> V[Nightly eval<br/>precision gate]
    K --> C
    M --> O[Monitoring<br/>review rate, stubs, latency]
```

**Take it to production**

- **Deployment**
  - Package as a container with a queue worker; each RFQ is one job, and `rfq_id` makes reruns idempotent.
  - Move to Vertex AI in a pinned region next to the customer data, with the key in a secrets manager.
- **Human in the loop**
  - Review UI shows each flagged line with its reason, the `as_written` quote and its page or sheet, and the candidates considered.
  - Nothing goes to a client without a sales rep's approval. Auto-approved lines still appear in the draft.
- **Feedback loop**
  - Reviewer corrections become answer-key lines and new `cross_reference.csv` rows, so the next RFQ matches directly.
- **Monitoring**
  - Watch the review rate, reasons per flag, stub rate (LLM or parse failures) and latency per stage.
  - Alert on a spike in review rate or stubs, which signals drift or an API problem.
- **Quality gate**
  - Run the eval nightly and on every prompt, model or threshold change. A drop in precision blocks the deploy.
- **Reliability**
  - Retries with backoff on Gemini calls.
  - Any failure produces a stub output marked `needs_review`, never a silent drop.
  - Keep the intermediate artifacts for audit.
- **Catalog updates**
  - Reload `products.csv` and the cross references and rebuild BM25 on change.
  - Discontinued parts flow through `replaced_by`.
- **Security and cost**
  - Customer documents stay in-region, logs contain no keys, and access is per sales team.
  - Each RFQ makes one extraction call and at most one batched matching call; cached extraction keeps reruns cheap.
