"""Extraction layer: make sense of an ingested RFQ.

Turns IngestedRFQ text into ExtractedRFQ line items (quantity, unit, what was asked,
flags for anything ambiguous). Gemini does the reading; code then verifies the result:
every line must quote the source verbatim, the customer must exist, lines are renumbered.

Matching to Ridgeline part numbers is the next layer, not this one.

Run:  uv run python -m ridgeline.extraction [file_or_dir ...]   (default: data/rfqs)
"""

import csv
import re
import sys
from pathlib import Path

from ridgeline import llm
from ridgeline.ingestion import RFQ_DIR, ingest_file, render
from ridgeline.objects import ExtractedRFQ, IngestedRFQ

CUSTOMERS_CSV = Path("data/customers.csv")
OUT_DIR = Path("artifacts/extracted")
RL_PART = re.compile(r"RL\d{6}")

PROMPT = """You read requests for quote (RFQs) sent to Ridgeline Industrial Supply and list
exactly what the customer is asking for. The RFQ text is below. Each block starts with
its location in the source file, like "--- [page 1] ---".

KNOWN CUSTOMERS (customer_id, name):
{customers}

Return JSON with:
- customer_id / customer_name: the customer who sent the RFQ, chosen from the list above
  (use the sender's company, email domain, signature). null if none fits.
- lines: one entry per item requested, in the order they appear.
- non_item_rows: delivery notes, deadlines or instructions that are not items (verbatim).
  Greetings, signatures and email headers are dropped entirely.

For each line:
- as_written: a VERBATIM, contiguous quote of the text that requests the item, copied
  character for character from one block (for spreadsheet rows, copy the row text).
- source_location: the location of the block the quote comes from, e.g. "page 1".
- quantity: the final number requested; null if vague or missing.
- unit: the customer's unit, normalized: EA, BX, CS, PR, PAIL, FT, GAL, ... Use EA when
  items are counted with no unit. Do NOT convert units.
- customer_part_number: any part number the customer wrote (RL..., NF-..., APX-...), else null.
- description: a CLEAN item description built ONLY from the customer's words:
  item type first, then size, then spec/material, separated by commas. Expand
  abbreviations (gr5 -> grade 5, brgs -> bearings, buna -> Buna-N, ss -> stainless steel,
  1 1/2 -> 1-1/2) and resolve references to other lines. Keep every size exactly with its
  unit mark (1/2\\" stays 1/2\\", 10ft -> 10 ft): losing an inch mark changes the item.
  Never add facts the customer did not give: do not pick a product type, standard or
  variant for them (keep "bolt" as bolt, "sealed" as sealed). Drop quantities and
  packaging from the description.
  If the customer gave only a part number, write "Equivalent of <supplier> <part>" when the
  supplier is clear from the prefix (NF- = Northfield, APX- = Apex), else "Part <part>".
  Examples:
    "6205 2RS brgs x 30"              -> "Bearing 6205-2RS"
    "1/2-13 x 2\\" grade 8 hex bolts"  -> "Hex bolt, 1/2-13 x 2\\", grade 8"
    "#40 chain 10ft x 2 bx"           -> "Chain #40, 10 ft"
    "RL159429 x 3"                    -> "Part RL159429"
- ridgeline_part_number: only when the customer wrote a Ridgeline number (RL + 6 digits).
- flags / note: see the rules. note explains any interpretation in one sentence; else null.

Rules for messy requests (never guess; flag instead):
- Email chains: the NEWEST message wins. If a later message changes an item (quantity or
  spec), use the final values, quote the ORIGINAL item line in as_written, flag
  "modified_in_thread" and say in note what changed and who changed it. Items that a later
  message confirms unchanged are not flagged.
- An item that refers to another line ("same as above but 1/2\\""): resolve the
  description from that line, flag "references_other_line".
- An item that refers to history not in the text ("same as last order", "the usual"):
  do not guess the product, flag "needs_human_review".
- Vague quantity ("a few boxes"): quantity null, flag "ambiguous_quantity".
- No quantity at all (including "the usual" with no number): quantity null, flag
  "missing_quantity". Flags combine: one line can have several.
- Customer accepts equivalents for an item ("whatever you have that's equivalent"):
  flag "substitute_ok".
- A bare number with a side remark about packaging ("bolts - 300 (we usually get boxes)"):
  the number counts pieces, so unit is EA (quantity 300, unit EA). The remark is a
  packaging preference, not the unit: mention it in note.

RFQ:
{rfq_text}
"""


def load_customers(path: Path = CUSTOMERS_CSV) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row["customer_id"]: row["name"] for row in csv.DictReader(f)}


def _norm(text: str) -> str:
    """Whitespace-insensitive form used to check quotes (xlsx ' | ' separators ignored)."""
    return " ".join(text.replace("|", " ").split()).lower()


def verify(extracted: ExtractedRFQ, rfq: IngestedRFQ, customers: dict[str, str]) -> ExtractedRFQ:
    """Deterministic checks on the LLM output. Never trusts it for ids or provenance."""
    out = extracted.model_copy(deep=True)
    out.rfq_id, out.source_file = rfq.rfq_id, rfq.source_file

    if out.customer_id not in customers:
        if out.customer_id is not None or out.customer_name:
            out.non_item_rows.append(f"customer_not_found: {out.customer_id} / {out.customer_name}")
        out.customer_id = None
    else:
        out.customer_name = customers[out.customer_id]

    texts = {item.location: _norm(item.text) for item in rfq.content}
    for i, line in enumerate(out.lines, start=1):
        line.line = i
        source = texts.get(line.source_location)
        if source is None or _norm(line.as_written) not in source:
            line.flags.append("source_not_found")
        # A Ridgeline number counts only if the customer literally wrote it.
        written = RL_PART.findall(line.as_written)
        line.ridgeline_part_number = written[0] if len(written) == 1 else None
    return out


def extract(rfq: IngestedRFQ, customers: dict[str, str] | None = None) -> ExtractedRFQ:
    customers = customers if customers is not None else load_customers()
    customer_list = "\n".join(f"{cid}, {name}" for cid, name in customers.items())
    prompt = PROMPT.format(customers=customer_list, rfq_text=render(rfq))
    raw = llm.generate([prompt], schema=ExtractedRFQ)
    return verify(ExtractedRFQ.model_validate_json(raw), rfq, customers)


def _fmt_qty(q: float | None) -> str:
    if q is None:
        return "?"
    return str(int(q)) if q.is_integer() else str(q)


def show(ex: ExtractedRFQ) -> str:
    """Readable table of an extracted RFQ."""
    out = [
        "=" * 100,
        f"{ex.rfq_id}   source: {ex.source_file}",
        f"customer: {ex.customer_id} {ex.customer_name}",
        f"{'#':>2} {'qty':>5} {'unit':<5} {'cust part':<16} {'RL part':<9} "
        f"{'description':<40} flags",
    ]
    for ln in ex.lines:
        out.append(
            f"{ln.line:>2} {_fmt_qty(ln.quantity):>5} {ln.unit or '?':<5} "
            f"{ln.customer_part_number or '':<16} {ln.ridgeline_part_number or '':<9} "
            f"{ln.description[:40]:<40} {','.join(ln.flags)}"
        )
        out.append(f"{'':>9}[{ln.source_location}] {ln.as_written!r}")
        if ln.note:
            out.append(f"{'':>9}note: {ln.note}")
    for row in ex.non_item_rows:
        out.append(f"non-item: {row}")
    return "\n".join(out)


def main(paths: list[str]) -> int:
    files = []
    for p in map(Path, paths or [RFQ_DIR]):
        files += sorted(p.iterdir()) if p.is_dir() else [p]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    customers = load_customers()
    failures = 0
    for path in files:
        try:
            ex = extract(ingest_file(path), customers)
        except Exception as exc:  # keep going; one bad file shouldn't stop the batch
            failures += 1
            print(f"{'=' * 100}\n{path.stem}   FAILED: {exc}\n")
            continue
        (OUT_DIR / f"{ex.rfq_id}.json").write_text(ex.model_dump_json(indent=2), encoding="utf-8")
        print(show(ex) + "\n")
    print(f"{len(files) - failures}/{len(files)} extracted, JSON saved to {OUT_DIR.as_posix()}/")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
