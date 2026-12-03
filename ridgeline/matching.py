"""Matching layer: map each extracted line to a Ridgeline part, waterfall style.

  0. skip   - extraction says a human must decide (e.g. "same as last order")
  1. direct - the customer wrote an RL number that is in products.csv       (0.98)
  2. xref   - cross_reference.csv maps the competitor part number           (0.95 / 0.80 / 0.50)
  3. fuzzy  - BM25 over product descriptions; unsure cases go to Gemini     (computed / 0.70 / 0.50)
  4. none   - no match

Then: discontinued parts follow replaced_by, quantities convert to the catalog unit,
and needs_review is set from the confidence threshold and blocking flags.

Run:  uv run python -m ridgeline.matching [--fresh] [file_or_dir ...]   (default: data/rfqs)
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

from ridgeline import llm
from ridgeline.extraction import OUT_DIR as EXTRACTED_DIR
from ridgeline.extraction import extract
from ridgeline.ingestion import RFQ_DIR, ingest_file
from ridgeline.objects import (
    ExtractedLine,
    ExtractedRFQ,
    LLMChoices,
    MatchedLine,
    MatchedRFQ,
)

PRODUCTS_CSV = Path("data/products.csv")
XREF_CSV = Path("data/cross_reference.csv")
MATCHED_DIR = Path("artifacts/matched")
OUTPUT_DIR = Path("outputs")

THRESHOLD = 0.8  # below this confidence a line needs review
CONF_DIRECT, CONF_XREF, CONF_XREF_NOTE, CONF_XREF_CONFLICT = 0.98, 0.95, 0.80, 0.50
CONF_LLM_AGREES, CONF_LLM_DIFFERS = 0.70, 0.50  # below THRESHOLD: an LLM pick is a judgement call
TOP_K = 5

# MOTTO: sending a client an uncertain quote hurts more than asking a human to verify it.
# Any doubt about the part, the quantity or the unit sends the line to review.
# Flags that force review, with the reason shown to the reviewer in the note:
REVIEW_REASONS = {
    "needs_human_review": "customer refers to something not in the request",
    "ambiguous_quantity": "quantity is vague",
    "missing_quantity": "quantity not given",
    "source_not_found": "line could not be traced to the source text",
    "not_carried": "no matching product",
    "unknown_part_number": "competitor part number not in cross-reference",
    "cross_reference_conflict": "cross-reference maps this part to several products",
    "cross_reference_caution": "cross-reference row carries a warning note",
    "unit_conversion_rounded": "quantity rounded up to whole packs",
    "unit_mismatch": "customer unit differs from catalog unit",
    "unit_assumed": "customer gave no unit",
    "references_other_line": "item resolved from another line",
    "modified_in_thread": "quantity/spec taken from a later message in the thread",
    "stub": "RFQ could not be processed",
}
BLOCKING_FLAGS = set(REVIEW_REASONS)
OUTPUT_TOP_KEYS = ["rfq_id", "customer_id", "customer_name", "lines", "non_item_rows"]
OUTPUT_LINE_KEYS = [
    "line",
    "as_written",
    "quantity",
    "unit",
    "ridgeline_part_number",
    "match_method",
    "confidence",
    "needs_review",
    "flags",
    "note",
]

# --- Text normalization (same function for catalog and customer text) ---------

STOPWORDS = {"in", "x", "of", "the", "a", "ea", "and", "for", "with", "to", "size"}
SYNONYMS = {
    "bolt": "screw",
    "brg": "bearing",
    "hyd": "hydraulic",
    "ss": "stainless",
    "large": "l",
    "medium": "m",
    "small": "s",
}
UNIT_WORDS = r"\b(ea|each|pcs?|box|boxes|bx|cases?|cs|pairs?|pr|pails?|packs?|pk|ft|feet|rolls?)\b"


def normalize(text: str) -> list[str]:
    t = text.lower().replace('"', " ").replace("inch", " ")
    t = re.sub(r"(\d+)[ -](\d+/\d+)", r"\1-\2", t)  # 1 1/2 -> 1-1/2
    t = re.sub(r"(\d+/\d+)-(\d+)\b", r"\1 \2", t)  # thread 1/2-13 -> 1/2 13
    t = re.sub(r"\bgr(?:ade)?\.?\s*(\d)\b", r"grade\1", t)  # gr5 / grade 5 -> grade5
    t = re.sub(r"\bgallons?\b", "gal", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(hp|rpm|micron|mil|gal|lb|ft)\b", r"\1\2", t)  # 5 hp -> 5hp
    t = re.sub(r"(\d+)\s*#", r"\1lb", t)  # 150# -> 150lb
    t = t.replace("#", " ")
    tokens = []
    for tok in re.findall(r"\d+-\d+/\d+|[a-z0-9]+(?:[./][a-z0-9]+)*", t):
        if tok.isalpha() and len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tok = SYNONYMS.get(tok, tok)
        if tok not in STOPWORDS:
            tokens.append(tok)
    return tokens


def part_key(part_number: str) -> str:
    return re.sub(r"[\s-]", "", part_number.upper())


# --- Catalog ------------------------------------------------------------------


class Catalog:
    """products.csv + cross_reference.csv + a BM25 index over product descriptions."""

    def __init__(self, products_csv: Path = PRODUCTS_CSV, xref_csv: Path = XREF_CSV):
        with products_csv.open(encoding="utf-8", newline="") as f:
            self.products = {row["part_number"]: row for row in csv.DictReader(f)}
        with xref_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.xref: dict[str, list[dict]] = {}
        self.xref_sources: dict[str, list[str]] = {}  # RL -> competitor parts pointing at it
        for row in rows:
            self.xref.setdefault(part_key(row["competitor_part_number"]), []).append(row)
            self.xref_sources.setdefault(row["ridgeline_part_number"], []).append(
                row["competitor_part_number"]
            )
        self.part_numbers = list(self.products)
        self.docs = [normalize(self.products[p]["description"]) for p in self.part_numbers]
        self.bm25 = BM25Okapi(self.docs, k1=1.5, b=0.3)

    def search(self, text: str, k: int = TOP_K) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(normalize(text))
        ranked = sorted(zip(self.part_numbers, scores), key=lambda x: -x[1])
        return ranked[:k]

    def confidence(self, text: str, ranked: list[tuple[str, float]]) -> float:
        """idf-weighted share of query words found in the top hit, damped by a thin margin."""
        query = [t for t in dict.fromkeys(normalize(text)) if t in self.bm25.idf]
        if not query or not ranked or ranked[0][1] <= 0:
            return 0.0
        top_doc = set(self.docs[self.part_numbers.index(ranked[0][0])])
        weight = {t: max(self.bm25.idf[t], 0.01) for t in query}
        coverage = sum(w for t, w in weight.items() if t in top_doc) / sum(weight.values())
        s1 = ranked[0][1]
        s2 = ranked[1][1] if len(ranked) > 1 else 0.0
        gap = (s1 - s2) / s1
        return round(coverage * min(1.0, 0.5 + 2 * gap), 2)

    def has_item_word(self, text: str, part: str) -> bool:
        """No-match gate: at least one real word (not a number/code) of the query is in the hit."""
        doc = set(self.docs[self.part_numbers.index(part)])
        return any(t.isalpha() and len(t) >= 3 and t in doc for t in normalize(text))


# --- Unit conversion ------------------------------------------------------------


def convert_unit(
    quantity: float | None, unit: str | None, as_written: str, product: dict
) -> tuple[float | None, str | None, list[str], list[str]]:
    """Return (quantity, unit, flags, notes) expressed in the catalog unit."""
    cat_unit, desc = product["unit"], product["description"].lower()
    if quantity is None:
        return None, unit or cat_unit, [], []
    if unit == cat_unit:
        return quantity, unit, [], []
    stated = re.search(UNIT_WORDS, as_written.lower()) is not None
    pack = re.search(r"(?:box|case|pack|roll) of (\d+)", desc)
    if not stated and not pack:  # e.g. "RL159429 x 3" for a chain sold per 10 ft box
        return quantity, cat_unit, ["unit_assumed"], [f"no unit given; quoted per {cat_unit}"]
    if stated and unit and unit.lower() in desc:  # e.g. PAIL for a "5 gallon pail" sold EA
        return quantity, cat_unit, [], [f"{unit} = 1 {cat_unit} ({product['description']})"]
    if unit == "EA" and pack:  # pieces -> packs of N
        size = int(pack.group(1))
        packs = math.ceil(quantity / size)
        note = f"{_num(quantity)} EA = {packs} {cat_unit} of {size}"
        flags = [] if stated else ["unit_assumed"]  # no unit written: pieces is a guess
        if not stated:
            note += " (no unit given, assumed pieces)"
        if quantity % size == 0:
            return float(packs), cat_unit, flags + ["unit_converted"], [note]
        return float(packs), cat_unit, flags + ["unit_conversion_rounded"], [note + ", rounded up"]
    return quantity, unit, ["unit_mismatch"], [f"customer unit {unit}, catalog unit {cat_unit}"]


def _num(q: float) -> str:
    return str(int(q)) if float(q).is_integer() else str(q)


# --- Waterfall -------------------------------------------------------------------


class Match:
    """Working state for one line while it goes through the waterfall."""

    def __init__(self, ln: ExtractedLine):
        self.ln = ln
        self.part: str | None = None
        self.method: str | None = None
        self.confidence: float | None = None
        self.flags: list[str] = list(ln.flags)
        self.notes: list[str] = [ln.note] if ln.note else []
        self.candidates: list[str] = []
        self.ranked: list[tuple[str, float]] = []  # BM25 hits waiting for the LLM

    def set(self, part: str | None, method: str | None, confidence: float | None):
        self.part, self.method, self.confidence = part, method, confidence


def _only_part_number(ln: ExtractedLine) -> bool:
    """The customer gave a part number and nothing to search on."""
    desc = ln.description.strip().lower()
    return desc.startswith(("equivalent of", "part ")) or (
        ln.customer_part_number is not None and desc == ln.customer_part_number.lower()
    )


def first_pass(ln: ExtractedLine, cat: Catalog) -> Match:
    """Steps 0-3 without the LLM. Lines that need the LLM keep their BM25 hits in .ranked."""
    m = Match(ln)

    if "needs_human_review" in ln.flags:  # 0. a human must decide; show options only
        hits = cat.search(ln.description, 3)
        m.candidates = [f"{p} ({s:.1f})" for p, s in hits if s > 0]
        if m.candidates:
            m.notes.append("possible: " + ", ".join(p for p, s in hits if s > 0))
        return m

    rl = ln.ridgeline_part_number
    if rl and rl in cat.products:  # 1. direct
        m.set(rl, "ridgeline_part_number", CONF_DIRECT)
        return m
    if rl:
        m.notes.append(f"{rl} is not in the catalog")

    rows = cat.xref.get(part_key(ln.customer_part_number or "")) or []
    targets = list(dict.fromkeys(r["ridgeline_part_number"] for r in rows))
    if len(targets) == 1:  # 2. cross-reference
        row = rows[0]
        if row["notes"]:
            m.set(targets[0], "cross_reference", CONF_XREF_NOTE)
            m.flags.append("cross_reference_caution")
            m.notes.append(f"cross-reference note: {row['notes']}")
        else:
            m.set(targets[0], "cross_reference", CONF_XREF)
        others = [c for c in cat.xref_sources[targets[0]] if c != row["competitor_part_number"]]
        if others:
            m.notes.append(f"{targets[0]} is also cross-referenced from {', '.join(others)}")
        return m
    if len(targets) > 1:
        scores = dict(zip(cat.part_numbers, cat.bm25.get_scores(normalize(ln.description))))
        best = max(targets, key=lambda p: scores[p])
        m.set(best, "cross_reference", CONF_XREF_CONFLICT)
        m.flags.append("cross_reference_conflict")
        m.candidates = targets
        m.notes.append(f"{ln.customer_part_number} maps to {', '.join(targets)} in cross-reference")
        return m

    hits = cat.search(ln.description)  # 3. fuzzy
    m.candidates = [f"{p} ({s:.1f})" for p, s in hits if s > 0]
    if not hits or hits[0][1] <= 0 or not cat.has_item_word(ln.description, hits[0][0]):
        m.flags.append("unknown_part_number" if _only_part_number(ln) else "not_carried")
        return m
    conf = cat.confidence(ln.description, hits)
    if conf >= THRESHOLD:
        m.set(hits[0][0], "description", conf)
    else:
        m.ranked = hits  # the LLM decides
    return m


LLM_PROMPT = """You match lines of a customer's request for quote to Ridgeline catalog products.
For each line, choose the candidate that IS the product the customer asked for.
- Answer "none" if no candidate is that product (Ridgeline does not carry it).
- Answer "ambiguous" if several candidates fit and the request does not say which.
- Never choose a product with a different size, grade, rating or spec than requested.

{lines}"""


def llm_pass(matches: list[Match], cat: Catalog) -> None:
    """One Gemini call per RFQ for every line BM25 was unsure about."""
    pending = [m for m in matches if m.ranked]
    if not pending:
        return
    blocks = []
    for m in pending:
        cands = "\n".join(
            f"  - {p}: {cat.products[p]['description']} (sold per {cat.products[p]['unit']})"
            for p, s in m.ranked
            if s > 0
        )
        blocks.append(
            f"line {m.ln.line}: {m.ln.description} "
            f"(customer asked {_num(m.ln.quantity) if m.ln.quantity else '?'} {m.ln.unit or ''})"
            f"\n{cands}"
        )
    raw = llm.generate([LLM_PROMPT.format(lines="\n\n".join(blocks))], schema=LLMChoices)
    picks = {c.line: c for c in LLMChoices.model_validate_json(raw).choices}

    for m in pending:
        pick = picks.get(m.ln.line)
        allowed = {p for p, s in m.ranked if s > 0}
        if pick is None:
            m.flags.append("needs_human_review")
        elif pick.choice in allowed:
            agrees = pick.choice == m.ranked[0][0]
            m.set(pick.choice, "llm", CONF_LLM_AGREES if agrees else CONF_LLM_DIFFERS)
            m.notes.append(f"LLM: {pick.reason}")
        elif pick.choice == "none":
            m.flags.append("not_carried")
            m.notes.append(f"LLM: {pick.reason}")
        else:  # "ambiguous" or a part outside the candidates
            m.flags.append("needs_human_review")
            m.notes.append(f"LLM: {pick.reason}")
        m.ranked = []


def finish(m: Match, cat: Catalog) -> MatchedLine:
    """Discontinued replacement, unit conversion, needs_review."""
    ln = m.ln
    quantity, unit = ln.quantity, ln.unit
    seen = set()
    while m.part and cat.products[m.part]["status"] == "discontinued" and m.part not in seen:
        seen.add(m.part)
        replacement = cat.products[m.part]["replaced_by"]
        if replacement not in cat.products:
            m.flags.append("discontinued")
            m.notes.append(f"{m.part} is discontinued with no replacement")
            m.set(None, None, None)
            break
        m.notes.append(f"{m.part} discontinued, replaced by {replacement}")
        m.flags.append("discontinued_replaced")
        m.part = replacement

    if m.part:
        quantity, unit, unit_flags, unit_notes = convert_unit(
            ln.quantity, ln.unit, ln.as_written, cat.products[m.part]
        )
        m.flags += unit_flags
        m.notes += unit_notes

    flags = list(dict.fromkeys(m.flags))
    needs_review = (
        m.confidence is None or m.confidence < THRESHOLD or bool(BLOCKING_FLAGS & set(flags))
    )
    # When in doubt, say why a human should look: guesses must not pass as certainties.
    doubts = []
    if m.method == "llm":
        doubts.append("part chosen by LLM")
    elif m.part and m.confidence is not None and m.confidence < THRESHOLD:
        doubts.append(f"low match confidence {m.confidence:.2f}")
    doubts += [REVIEW_REASONS[f] for f in flags if f in REVIEW_REASONS]
    if doubts:
        m.notes.append("review: " + "; ".join(doubts))
    return MatchedLine(
        line=ln.line,
        as_written=ln.as_written,
        quantity=quantity,
        unit=unit,
        ridgeline_part_number=m.part,
        match_method=m.method,
        confidence=m.confidence,
        needs_review=needs_review,
        flags=flags,
        note=" | ".join(m.notes) or None,
        source_location=ln.source_location,
        description=ln.description,
        customer_part_number=ln.customer_part_number,
        customer_quantity=ln.quantity,
        customer_unit=ln.unit,
        candidates=m.candidates,
    )


def match_rfq(ex: ExtractedRFQ, cat: Catalog) -> MatchedRFQ:
    matches = [first_pass(ln, cat) for ln in ex.lines]
    llm_pass(matches, cat)
    return MatchedRFQ(
        rfq_id=ex.rfq_id,
        source_file=ex.source_file,
        customer_id=ex.customer_id,
        customer_name=ex.customer_name,
        lines=[finish(m, cat) for m in matches],
        non_item_rows=ex.non_item_rows,
    )


def stub_rfq(rfq_id: str, source_file: str, reason: str) -> MatchedRFQ:
    """Fallback when an RFQ can't be processed: one line asking a human to handle it."""
    return MatchedRFQ(
        rfq_id=rfq_id,
        source_file=source_file,
        customer_id=None,
        customer_name=None,
        lines=[
            MatchedLine(
                line=1,
                as_written="entire RFQ",
                quantity=None,
                unit=None,
                ridgeline_part_number=None,
                match_method=None,
                confidence=None,
                needs_review=True,
                flags=["stub"],
                note=reason,
                source_location="",
                description="entire RFQ",
                customer_part_number=None,
                customer_quantity=None,
                customer_unit=None,
                candidates=[],
            )
        ],
        non_item_rows=[],
    )


def to_output(m: MatchedRFQ) -> dict:
    """The deliverable: only the fields check_submission.py expects."""
    data = m.model_dump()
    data["lines"] = [{k: ln[k] for k in OUTPUT_LINE_KEYS} for ln in data["lines"]]
    for ln in data["lines"]:
        if ln["quantity"] is not None and float(ln["quantity"]).is_integer():
            ln["quantity"] = int(ln["quantity"])
    return {k: data[k] for k in OUTPUT_TOP_KEYS}


# --- Running ---------------------------------------------------------------------


def load_or_extract(path: Path, fresh: bool = False) -> ExtractedRFQ:
    cached = EXTRACTED_DIR / f"{path.stem}.json"
    if cached.exists() and not fresh:
        return ExtractedRFQ.model_validate_json(cached.read_text(encoding="utf-8"))
    ex = extract(ingest_file(path))
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    cached.write_text(ex.model_dump_json(indent=2), encoding="utf-8")
    return ex


def run_file(path: Path, cat: Catalog, fresh: bool = False) -> MatchedRFQ:
    try:
        ex = load_or_extract(path, fresh)
        if not ex.lines:
            return stub_rfq(path.stem, path.as_posix(), "no line items could be extracted")
        return match_rfq(ex, cat)
    except Exception as exc:  # one broken RFQ still gets its output file
        return stub_rfq(path.stem, path.as_posix(), f"pipeline failed: {exc}")


def show(m: MatchedRFQ) -> str:
    out = [
        "=" * 118,
        f"{m.rfq_id}   customer: {m.customer_id} {m.customer_name}",
        f"{'#':>2} {'qty':>5} {'unit':<5} {'part':<9} {'method':<21} {'conf':>4} {'rev':<3} "
        f"{'description':<38} flags",
    ]
    for ln in m.lines:
        qty = "?" if ln.quantity is None else _num(ln.quantity)
        conf = "-" if ln.confidence is None else f"{ln.confidence:.2f}"
        out.append(
            f"{ln.line:>2} {qty:>5} {ln.unit or '?':<5} {ln.ridgeline_part_number or '-':<9} "
            f"{ln.match_method or '-':<21} {conf:>4} {'YES' if ln.needs_review else '':<3} "
            f"{ln.description[:38]:<38} {','.join(ln.flags)}"
        )
        if ln.note:
            out.append(f"{'':>9}note: {ln.note}")
    return "\n".join(out)


def main(args: list[str]) -> int:
    fresh = "--fresh" in args
    paths = [a for a in args if a != "--fresh"]
    files = []
    for p in map(Path, paths or [RFQ_DIR]):
        files += sorted(p.iterdir()) if p.is_dir() else [p]

    cat = Catalog()
    MATCHED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in files:
        m = run_file(path, cat, fresh)
        (MATCHED_DIR / f"{m.rfq_id}.json").write_text(m.model_dump_json(indent=2), "utf-8")
        (OUTPUT_DIR / f"{m.rfq_id}.json").write_text(
            json.dumps(to_output(m), indent=2), encoding="utf-8"
        )
        print(show(m) + "\n")
    print(f"{len(files)} RFQs matched, deliverables in {OUTPUT_DIR.as_posix()}/")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
