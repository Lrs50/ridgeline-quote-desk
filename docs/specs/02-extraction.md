# Spec 02: Extraction

Second layer of the RFQ pipeline. It reads the text of an `IngestedRFQ` (spec 01) and works
out what the customer is asking for: who the customer is, the line items, quantities and
units, and anything ambiguous. Every line stays traceable to its source.

**Not in scope:** matching to Ridgeline part numbers (cross-reference, catalog, discontinued,
not-carried items) and unit conversion. That's spec 03. Extraction fills
`ridgeline_part_number` only when the customer wrote an RL number themselves.

## Objects (`ridgeline/objects.py`, where every Pydantic model lives)

```python
class ExtractedLine(BaseModel):
    line: int                          # 1, 2, 3... renumbered by code, never trusted from the LLM
    as_written: str                    # VERBATIM quote from the source text (provenance)
    source_location: str               # ContentItem.location it was quoted from, e.g. "page 1"
    quantity: float | None             # final quantity after thread changes; null if vague or missing
    unit: str | None                   # customer's unit, normalized: EA, BX, CS, PR, PAIL, FT...
    customer_part_number: str | None   # any part number the customer wrote (RL..., NF-..., APX-...)
    description: str                   # what the item is, with references resolved
    ridgeline_part_number: str | None  # only if the customer wrote an RL number
    flags: list[str]
    note: str | None                   # the reasoning behind any interpretation

class ExtractedRFQ(BaseModel):
    rfq_id: str
    source_file: str
    customer_id: str | None            # must exist in data/customers.csv
    customer_name: str | None
    lines: list[ExtractedLine]
    non_item_rows: list[str]           # delivery notes, instructions; kept, not dropped
```

## How it works (`ridgeline/extraction.py`)

1. `extract(rfq)` sends Gemini the ingested text with each item under its `--- [location] ---`
   header (via `ingestion.render`), the customer list (id and name from `data/customers.csv`)
   and the interpretation rules below. It asks for structured JSON (schema = `ExtractedRFQ`)
   at temperature 0, through `ridgeline/llm.py`.
2. `verify()` then checks the LLM output deterministically:
   - `rfq_id` and `source_file` always come from the ingested object.
   - Lines are renumbered 1..n.
   - **Provenance:** `as_written` must appear in the text at `source_location`. The check
     ignores whitespace, case and xlsx ` | ` separators. If it doesn't appear, the line is
     flagged `source_not_found`.
   - `customer_id` must be in `customers.csv`. If it isn't, it's set to null and a
     `customer_not_found: ...` row is added to `non_item_rows`. When it is, the name comes
     from the CSV.
   - `ridgeline_part_number` is set by code from an `RL\d{6}` that literally appears in
     `as_written`. Whatever the LLM put there is ignored.

## Interpretation rules (flags)

| Situation | Example | Result |
|---|---|---|
| Email chain | rfq_05 "make the motor 5HP not 3", "bump the gaskets to 40" | Newest message wins. `as_written` quotes the original line, and the final values go in quantity/description. Flag `modified_in_thread`, with a note on who changed what |
| Reference to another line | rfq_03 "same as above but 1/2"" | Description resolved from that line. Flag `references_other_line` |
| Reference to unknown history | rfq_01 "same as last order", rfq_04 "the usual" | Not guessed. Flag `needs_human_review` |
| Vague quantity | rfq_06 "a few boxes" | quantity null, flag `ambiguous_quantity` |
| No quantity | rfq_06 "o-rings 214 buna" | quantity null, flag `missing_quantity` |
| Packaging remark | rfq_06 "300 (we usually get boxes)" | 300 EA, with the remark in the note |
| Equivalents accepted | rfq_06 "whatever you have thats equivalent", rfq_02 "Equivalent items acceptable" | Flag `substitute_ok` |
| Not an item | "Deliver to Plant 2…", deadlines | Goes in `non_item_rows`. Greetings, signatures and headers are dropped |
| Count with no unit | "10 A42 v-belts" | unit `EA` |
| Code check failures | | `source_not_found`, `customer_not_found` |

Flags can combine, for example `needs_human_review` + `missing_quantity` on "grease - the usual".

## Running

```
make extract                                  # all RFQs -> artifacts/extracted/*.json + printed table
make extract FILE=data/rfqs/rfq_06_messy.txt  # one RFQ
make test                                     # offline: verify() checks + mocked LLM
make test-live                                # + real Gemini on every messy case
```

## Tests (`tests/test_extraction.py`)

- **Offline:** `verify()` on hand-built outputs using the real RFQ texts. It covers invented
  quotes and wrong locations, xlsx quotes, renumbering and ids, unknown customers, and RL numbers
  the LLM missed or invented. There's also one wiring test with the LLM mocked.
- **Live:** every messy behaviour in the table above is asserted on rfq_01, 03, 04, 05 and 06,
  and every line of every RFQ must pass the provenance check.

## Evaluating (`evaluation/evaluate.py`)

```
make eval              # rfq_01-03 against data/answer_key, with a TOTAL line
make eval RFQ=rfq_03   # one RFQ (RFQ=03 also works)
make eval RFQ=06       # no answer key: extraction table + automatic checks
```

The pipeline runs fresh and its lines are compared **in order** with the answer key. For each
line it shows quantity, unit and the `needs_human_review` flag side by side (`ok` / `XX`),
plus scores for customer, line count, quantity, unit, review flag and provenance.
Differences that belong to part matching aren't counted, and are marked `*`:
- the matching flags `not_carried` and `discontinued_replaced`
- unit mismatches where the expected unit is the catalog unit of the expected part (PAIL → EA)

Only `evaluation/` reads `data/answer_key/`. `evaluation/results.json` gets written once
matching exists, because it needs match precision and recall.

## Clean request

Extraction returns a **clean request** that holds only the information the customer gave us.
It adds no questions, no catalog knowledge and no guesses. Choosing the product is matching's job.

`description` rules:
- Built from the customer's words only, in the form **item type, size, spec/material**.
- Abbreviations are expanded (gr5 → grade 5, brgs → bearings, buna → Buna-N, 1 1/2 → 1-1/2),
  and references to other lines are resolved.
- Sizes keep their unit marks exactly (1/2" stays 1/2"). Losing an inch mark changes the item.
- Nothing is added: "bolt" stays bolt (not "hex cap screw") and "sealed" stays sealed (not "2RS").
- Quantities and packaging stay out of the description.
- When the customer gave only a part number, it becomes `Equivalent of <supplier> <part>`
  (NF- = Northfield, APX- = Apex), or `Part <part>`.

### Worked example: rfq_06 (Granite Peak Mining, C1008)

rfq_06 is held out: no prompt example comes from it, so the live test checks that the rules
generalize.

| as_written | clean description | qty | unit | flags / note |
|---|---|---|---|---|
| bolts 3/8 x 1 1/2 gr5 - 300 (we usually get boxes) | Bolt, 3/8 x 1-1/2, grade 5 | 300 | EA | note: usually buys boxes |
| nitrile gloves L - a few boxes | Nitrile gloves, size L | null | BX | ambiguous_quantity |
| NF-778812 x 4 (whatever you have thats equivalent) | Equivalent of Northfield NF-778812 | 4 | EA | substitute_ok |
| 6205 bearings sealed qty 24 | Bearing, 6205, sealed | 24 | EA | |
| forklift tires 18x7-8 x4 | Forklift tire, 18x7-8 | 4 | EA | |
| o-rings 214 buna | O-ring, 214, Buna-N | null | null | missing_quantity |

non_item_rows: "need asap for the crusher rebuild"
