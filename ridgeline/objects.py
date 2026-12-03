"""All Pydantic models used across the pipeline."""

from typing import Literal

from pydantic import BaseModel

# --- Ingestion ---------------------------------------------------------------


class ContentItem(BaseModel):
    location: str  # where in the source file: "page 1", "sheet RFQ", "full text", "image"
    text: str


class IngestedRFQ(BaseModel):
    rfq_id: str
    source_file: str
    content: list[ContentItem]


# --- Extraction --------------------------------------------------------------


class ExtractedLine(BaseModel):
    line: int  # 1, 2, 3... renumbered by code, never trusted from the LLM
    as_written: str  # verbatim quote from the source text (provenance)
    source_location: str  # ContentItem.location the quote comes from, e.g. "page 1"
    quantity: float | None  # final quantity after thread changes; null if vague or missing
    unit: str | None  # customer's unit, normalized: EA, BX, CS, PR, PAIL, FT...
    customer_part_number: str | None  # any part number the customer wrote (RL..., NF-..., APX-...)
    description: str  # clean item description from the customer's words only (no guesses)
    ridgeline_part_number: str | None  # only when the customer wrote an RL number
    flags: list[str]
    note: str | None  # reasoning behind any interpretation


class ExtractedRFQ(BaseModel):
    rfq_id: str
    source_file: str
    customer_id: str | None  # must exist in data/customers.csv
    customer_name: str | None
    lines: list[ExtractedLine]
    non_item_rows: list[str]  # delivery notes, instructions: kept, not dropped


# --- Matching ----------------------------------------------------------------

MatchMethod = Literal["ridgeline_part_number", "cross_reference", "description", "llm"]


class MatchedLine(BaseModel):
    # deliverable fields (exactly what outputs/ contains)
    line: int
    as_written: str
    quantity: float | None  # in the Ridgeline catalog unit after conversion
    unit: str | None
    ridgeline_part_number: str | None
    match_method: MatchMethod | None
    confidence: float | None  # 0-1
    needs_review: bool
    flags: list[str]
    note: str | None
    # provenance: kept in artifacts/matched, trimmed from outputs/
    source_location: str
    description: str  # clean description from extraction
    customer_part_number: str | None
    customer_quantity: float | None
    customer_unit: str | None
    candidates: list[str]  # what was considered, e.g. "RL165435 (0.84)"


class LLMChoice(BaseModel):  # Gemini's pick among BM25 candidates for one line
    line: int
    choice: str  # a candidate RL part number, "none" (not carried) or "ambiguous"
    reason: str


class LLMChoices(BaseModel):
    choices: list[LLMChoice]


class MatchedRFQ(BaseModel):
    rfq_id: str
    source_file: str
    customer_id: str | None
    customer_name: str | None
    lines: list[MatchedLine]
    non_item_rows: list[str]
