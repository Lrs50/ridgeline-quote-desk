# Spec 03: Matching

> **Motto: sending a client a quote that isn't certain hurts more than asking a human to verify it.**
> When in doubt about the part, the quantity or the unit, the line goes to review.
>
> - `confidence`: how sure we are that we have **the right part**. Precision and recall are
>   measured on this.
> - `needs_review`: whether **the whole quote line** (part, quantity, unit) is safe to send
>   unseen. It is `confidence < 0.8` OR any flag below.

| Flag | Reason shown to the reviewer (`review: ...` in the note) |
|---|---|
| needs_human_review | customer refers to something not in the request |
| ambiguous_quantity | quantity is vague |
| missing_quantity | quantity not given |
| source_not_found | line could not be traced to the source text |
| not_carried | no matching product |
| unknown_part_number | competitor part number not in cross-reference |
| cross_reference_conflict | cross-reference maps this part to several products |
| cross_reference_caution | cross-reference row carries a warning note |
| unit_conversion_rounded | quantity rounded up to whole packs |
| unit_mismatch | customer unit differs from catalog unit |
| unit_assumed | customer gave no unit |
| references_other_line | item resolved from another line |
| modified_in_thread | quantity/spec taken from a later message in the thread |
| stub | RFQ could not be processed |
| (method `llm`) | part chosen by LLM |

Not sent to review, because each is certain: a discontinued part replaced by the catalog's own
`replaced_by` when the customer accepts substitutions (noted), PAIL → EA for a product that is
a 5 gallon pail, and an exact pieces → packs conversion such as 300 EA → 3 BX of 100.

`evaluation/results.json` records the policy in `additional_metrics.review_policy`, together
with `review_rate` and a `review_reasons` count.

## Context
Extraction gives a clean, traceable request per RFQ (`artifacts/extracted/*.json`). Matching maps each line to a Ridgeline part using the waterfall you described, gives each match a confidence score and a needs_review decision, and writes the six deliverable files `outputs/<rfq stem>.json` in the answer-key format (`ridgeline_part_number` + `confidence` + `needs_review`). 



## Objects (`ridgeline/objects.py`)
```python
class MatchedLine(BaseModel):
    # deliverable fields (exactly what check_submission expects)
    line: int
    as_written: str
    quantity: float | None             # in the Ridgeline catalog unit after conversion
    unit: str | None
    ridgeline_part_number: str | None
    match_method: Literal["ridgeline_part_number", "cross_reference", "description", "llm"] | None
    confidence: float | None           # 0-1
    needs_review: bool
    flags: list[str]
    note: str | None
    # provenance (kept in artifacts/matched, trimmed from outputs/)
    source_location: str
    description: str                   # clean description from extraction
    customer_part_number: str | None
    customer_quantity: float | None
    customer_unit: str | None
    candidates: list[str]              # e.g. "RL165435 (0.84)", what was considered

class MatchedRFQ(BaseModel):
    rfq_id: str; source_file: str; customer_id: str | None; customer_name: str | None
    lines: list[MatchedLine]; non_item_rows: list[str]
```
- `artifacts/matched/<stem>.json` holds the full model, so provenance is never lost.
- `outputs/<stem>.json` is a trimmed export with only the checker's keys.

## Waterfall (`ridgeline/matching.py`; the first step that matches wins)
0. **Skip:** if extraction flagged `needs_human_review` ("same as last order", "the usual"), no part is picked. The plausible candidates go into `note`.
1. **Direct (`ridgeline_part_number`):** an RL number is in the catalog → confidence **0.98**.
2. **Cross-reference (`cross_reference`):** look up `customer_part_number` (uppercased, spaces/hyphens normalized).
   - One target → **0.95**.
   - The row has a risk note ("close sub", "pkg qty differs", "check thickness", "dup? …") → **0.80**, with the note copied into `note`.
   - **Same competitor part maps to several RLs** (NF-610338 → RL177128 *and* RL107716): flag `cross_reference_conflict`. BM25 on the description picks between them, confidence **0.5**, so it goes to review.
   - **Same RL targeted by several competitor parts** (RL125203 ← APX-VB-B55 and NF-266931; RL134671 ← APX-VB-A48 and APX-PO-7965): written in `note` so you see it, but no flag. It's legitimate (two suppliers carry the same belt), and the answer key expects `flags: []` on rfq_02 line 2.
   - Not found → go to step 3.
3. **Fuzzy (`description` / `llm`):** BM25 (`BM25Okapi(k1=1.5, b=0.3)`) over the product descriptions, matched against the clean `description` (never `as_written`, because of thread-corrected values).
   - **Normalization**, applied to both sides: lowercase; `"` → space; `1 1/2` → `1-1/2`; `gr5`/`grade 5` → `grade5`; number+unit bound into one token (`5hp`, `150lb` from `150#`, `10micron`); `#40` → `40`; split `6204-2RS` → `6204`, `2rs`; plurals → singular; a small synonym table (bolt→screw, brg→bearing, hyd→hydraulic, ss→stainless, push-in→push, large→l).
   - **Confidence** = idf-weighted query coverage of the top-1 × `min(1, 0.5 + 2·gap)`, where gap = (s1−s2)/s1.
   - **No-match gate:** if no alphabetic query word appears in the top-1, there's no match. The flag is `not_carried`, or `unknown_part_number` when the description is just a part number (NF-778812). This catches the chlorine test kit and the forklift tires.
   - **Confidence ≥ 0.8** → accept, method `description`.
   - **Otherwise** the top 5 go to Gemini, in one batched call per RFQ (schema: `{line, choice: RL… | "none" | "ambiguous", reason}`; any pick outside the candidates is discarded):
     - a pick → method `llm`, confidence 0.70 if it agrees with the BM25 top-1, else 0.50 (always below T: an LLM pick is a judgement call)
     - `none` → `not_carried`
     - `ambiguous` → `needs_human_review`
4. **No match:** part, method and confidence are all null.

**After any match:**
- **Discontinued:** follow `replaced_by` (with a cycle guard). The part is replaced, flag `discontinued_replaced`, note "RL150432 discontinued → RL120374".
- **Extraction flags** are carried through unchanged.

**Review:** one threshold **T = 0.8**. `needs_review = confidence is None or confidence < T or a blocking flag`. Blocking flags: needs_human_review, ambiguous_quantity, missing_quantity, source_not_found, not_carried, unknown_part_number, cross_reference_conflict, unit_conversion_rounded, unit_mismatch, stub.

## Unit conversion (to the catalog unit, in order)
1. Same as the catalog unit → keep it.
2. The customer didn't state a unit (no unit word in `as_written`) → catalog unit, same quantity. `RL159429 x 3` → 3 BX.
3. The customer's unit word appears in the catalog description → 1:1. 6 PAIL → 6 EA (the "5 gallon pail" is sold EA).
4. EA against a "box/case/pack of N" product:
   - divides exactly → convert and flag `unit_converted`, with a note. 300 bolts → **3 BX** of 100.
   - doesn't divide → round up and flag `unit_conversion_rounded` (review).
5. Anything else → keep the customer's quantity and unit, flag `unit_mismatch` (review).
6. Quantity null → no conversion.

## Stub
`stub_rfq(rfq_id, customer_id, reason)` builds one line: `as_written: "entire RFQ"`, `needs_review: true`, `flags: ["stub"]`, the reason in `note`. It's used **only** as a fallback if ingestion or extraction fails or returns no lines. rfq_04 is OCR'd and extracts into 5 good lines, so it gets fully processed.

## Expected results (from the agents' walkthrough)
- **rfq_01:**
  - 6204-2RS → RL171482 (desc); A42 → RL112676 (desc)
  - RL159429 → direct, 3 BX
  - 1/2-13 bolts → RL165435 (desc), 2 BX
  - grease → null, review
- **rfq_02:**
  - five lines via cross-ref; JIC → RL150432 → **RL120374** `discontinued_replaced`
  - HE10 → RL194646 (desc, not in the cross-ref)
- **rfq_03:**
  - six lines via cross-ref (PAIL → EA)
  - "same as above 1/2"" → RL172063 (desc/LLM)
  - chlorine kit → null `not_carried`
- **rfq_06** (no key):
  - bolts → RL142504, 3 BX
  - gloves → LLM picks the disposable box RL153354 (review: quantity unknown)
  - NF-778812 → `unknown_part_number`
  - 6205 sealed → RL104165 (2RS)
  - forklift tires → `not_carried`
  - o-ring 214 → RL165909 (review: no quantity)
- **Known risk:** 03-3 (1/2" valve vs 1-1/2") and 01-4 (gr8 vs gr5) have thin BM25 margins, so the LLM step decides them. Those lines may come back as method `llm`, not `description`.

## Evaluation (`evaluation/evaluate.py`)
- Pipeline per RFQ: ingest → extract → match. Lines are paired by position, and the expected part is compared after following `replaced_by`.
- **Prediction** = a non-null part with confidence ≥ T.
  - **match_precision** = correct predictions / predictions
  - **match_recall** = correct predictions / lines whose expected part is non-null
  - When the key expects null and we return null, it counts as a correct abstention, reported separately.
- **extraction_accuracy** = lines where quantity and unit are both correct / expected lines. Units are now compared after conversion, so the `*` exemption goes away.
- **Flags compared:** only the ones the key uses (needs_human_review, not_carried, discontinued_replaced). The extra flags we add (substitute_ok, unit_converted, …) are shown but not penalized.
- **`make eval RFQ=..`** adds the columns `ours | expected | method | conf | ok/FP/missed` and a `match P x/y R x/y @0.8` line.
- A full `make eval` writes **`evaluation/results.json`**:
  - `threshold: 0.8`, `extraction_accuracy`, `match_precision`, `match_recall`
  - `additional_metrics`: customer, line_count, review_flag, provenance, null_accuracy, by_method, P/R at {0.5, 0.8, 0.9}, llm_calls

## Running

```
make match FILE=data/rfqs/rfq_06_messy.txt   # one RFQ (uses cached extraction if present)
make run                                      # full pipeline for all 6 -> outputs/
make eval RFQ=rfq_02                          # per-line match table vs answer key
make eval                                     # all keyed RFQs + evaluation/results.json
```

## When in doubt → review

A line built on a judgement call is never auto-approved, even when the pick looks right:
- **Part chosen by the LLM:** confidence 0.70 / 0.50, below T = 0.8, so it always goes to review.
- **`references_other_line`** (the item was reconstructed from another line, e.g. "same as above but
  1/2\"") is a blocking flag.
- The note ends with `review: <reason>` ("part chosen by LLM", "item resolved from another line",
  "low match confidence 0.xx"), so the reviewer sees why.
- `modified_in_thread` is not blocking: a later message stating the new values is explicit.

Example: rfq_03 line 3 → RL172063, `llm`, 0.70, `needs_review: true`, note
`... | review: part chosen by LLM; item resolved from another line`.

In `make eval`, a right part below T shows as `review`: deferred, not wrong. It still counts
against recall (rfq_01–03: precision 100%, recall 94%).
