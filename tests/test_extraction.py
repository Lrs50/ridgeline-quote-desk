import json
from pathlib import Path

import pytest
from conftest import live

from ridgeline import extraction
from ridgeline.extraction import extract, load_customers, verify
from ridgeline.ingestion import ingest_file
from ridgeline.objects import ExtractedLine, ExtractedRFQ

RFQS = Path("data/rfqs")
CUSTOMERS = load_customers()


def make_line(as_written, location="full text", **kw) -> ExtractedLine:
    fields = dict(
        line=99,
        as_written=as_written,
        source_location=location,
        quantity=1,
        unit="EA",
        customer_part_number=None,
        description="x",
        ridgeline_part_number=None,
        flags=[],
        note=None,
    )
    return ExtractedLine(**(fields | kw))


def make_rfq(lines, customer_id="C1008") -> ExtractedRFQ:
    return ExtractedRFQ(
        rfq_id="llm-made-this-up",
        source_file="nope.txt",
        customer_id=customer_id,
        customer_name=None,
        lines=lines,
        non_item_rows=[],
    )


# --- verify(): deterministic checks, no API -----------------------------------


def test_verify_accepts_real_quote_and_flags_invented_one():
    rfq = ingest_file(RFQS / "rfq_06_messy.txt")
    ex = make_rfq(
        [
            make_line("nitrile gloves L - a few boxes"),
            make_line("nitrile  gloves L -\na few boxes"),  # whitespace differences are fine
            make_line("nitrile gloves XL - 5 boxes"),  # not in the RFQ
            make_line("o-rings 214 buna", location="page 1"),  # wrong location
        ]
    )
    out = verify(ex, rfq, CUSTOMERS)
    assert [ln.flags for ln in out.lines] == [[], [], ["source_not_found"], ["source_not_found"]]


def test_verify_accepts_xlsx_row_quote():
    rfq = ingest_file(RFQS / "rfq_03_tricounty.xlsx")
    ex = make_rfq(
        [
            make_line(' | same as above but 1/2" | 10 | EA', location="sheet RFQ"),
            make_line('same as above but 1/2" 10 EA', location="sheet RFQ"),
        ],
        customer_id="C1010",
    )
    assert all(ln.flags == [] for ln in verify(ex, rfq, CUSTOMERS).lines)


def test_verify_sets_ids_from_ingested_and_renumbers():
    rfq = ingest_file(RFQS / "rfq_06_messy.txt")
    lines = [make_line("o-rings 214 buna", line=n) for n in (5, 2, 9)]
    out = verify(make_rfq(lines), rfq, CUSTOMERS)
    assert (out.rfq_id, out.source_file) == ("rfq_06_messy", "data/rfqs/rfq_06_messy.txt")
    assert [ln.line for ln in out.lines] == [1, 2, 3]
    assert out.customer_name == "Granite Peak Mining"


def test_verify_drops_unknown_customer():
    rfq = ingest_file(RFQS / "rfq_06_messy.txt")
    out = verify(make_rfq([make_line("o-rings 214 buna")], customer_id="C9999"), rfq, CUSTOMERS)
    assert out.customer_id is None
    assert any(r.startswith("customer_not_found") for r in out.non_item_rows)


def test_verify_ridgeline_number_only_when_written():
    rfq = ingest_file(RFQS / "rfq_01_email.txt")
    ex = make_rfq(
        [
            make_line("RL159429 x 3"),  # LLM missed it -> code fills it
            make_line("10 A42 v-belts", ridgeline_part_number="RL112676"),  # LLM invented it
        ],
        customer_id="C1003",
    )
    out = verify(ex, rfq, CUSTOMERS)
    assert [ln.ridgeline_part_number for ln in out.lines] == ["RL159429", None]


def test_extract_with_mocked_llm(monkeypatch):
    canned = make_rfq(
        [
            make_line(
                '- 2" flange gaskets 150# - qty 20',
                quantity=40,
                flags=["modified_in_thread"],
                note="Rick bumped the gaskets from 20 to 40.",
            )
        ],
        customer_id="C1009",
    )
    seen = {}

    def fake_generate(contents, schema=None):
        seen["prompt"], seen["schema"] = contents[0], schema
        return canned.model_dump_json()

    monkeypatch.setattr(extraction.llm, "generate", fake_generate)
    out = extract(ingest_file(RFQS / "rfq_05_forwarded_chain.txt"), CUSTOMERS)

    assert seen["schema"] is ExtractedRFQ
    assert "C1009, Lakeshore Foods" in seen["prompt"]
    assert "--- [full text]" in seen["prompt"]  # text is sent with its location
    assert out.rfq_id == "rfq_05_forwarded_chain"
    assert out.lines[0].line == 1
    assert out.lines[0].quantity == 40
    assert out.lines[0].flags == ["modified_in_thread"]


# --- Live: real Gemini on the messy RFQs (make test-live) ---------------------


@pytest.fixture(scope="module")
def extracted():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = extract(ingest_file(RFQS / name), CUSTOMERS)
            print(extraction.show(cache[name]))
        return cache[name]

    return get


def find(ex: ExtractedRFQ, text: str) -> ExtractedLine:
    matches = [ln for ln in ex.lines if text.lower() in ln.as_written.lower()]
    assert len(matches) == 1, f"expected one line containing {text!r}: {ex.lines}"
    return matches[0]


@live
def test_live_forwarded_chain_newest_message_wins(extracted):
    ex = extracted("rfq_05_forwarded_chain.txt")
    assert ex.customer_id == "C1009"
    assert len(ex.lines) == 3
    motor = find(ex, "motor")
    assert motor.quantity == 2 and "5" in motor.description
    assert "modified_in_thread" in motor.flags
    gaskets = find(ex, "gasket")
    assert gaskets.quantity == 40 and "modified_in_thread" in gaskets.flags
    grease = find(ex, "grease")
    assert grease.quantity == 3 and "modified_in_thread" not in grease.flags


@live
def test_live_messy_phone_email(extracted):
    ex = extracted("rfq_06_messy.txt")
    assert ex.customer_id == "C1008"
    assert len(ex.lines) == 6
    gloves = find(ex, "gloves")
    assert gloves.quantity is None and "ambiguous_quantity" in gloves.flags
    orings = find(ex, "o-rings")
    assert orings.quantity is None and "missing_quantity" in orings.flags
    assert "substitute_ok" in find(ex, "NF-778812").flags
    bolts = find(ex, "bolts")
    assert bolts.quantity == 300 and bolts.unit == "EA"


@live
def test_live_messy_clean_request(extracted):
    """rfq_06 is held out: none of its lines are used as prompt examples."""
    ex = extracted("rfq_06_messy.txt")

    def desc(text):
        return find(ex, text).description.lower()

    bolts = desc("bolts")
    assert "grade 5" in bolts and "1-1/2" in bolts
    assert "gr5" not in bolts and "hex" not in bolts  # nothing the customer didn't say
    assert "northfield" in desc("NF-778812") and "nf-778812" in desc("NF-778812")
    assert "sealed" in desc("6205") and "2rs" not in desc("6205")
    assert "buna-n" in desc("o-rings")
    assert "glove" in desc("gloves") and "a few" not in desc("gloves")  # no qty in description
    assert find(ex, "forklift").quantity == 4
    assert find(ex, "6205").quantity == 24


@live
def test_live_spreadsheet_reference_and_delivery_note(extracted):
    ex = extracted("rfq_03_tricounty.xlsx")
    assert ex.customer_id == "C1010"
    assert len(ex.lines) == 8
    same = find(ex, "same as above")
    assert "references_other_line" in same.flags and '1/2"' in same.description
    assert any("Deliver to Plant 2" in row for row in ex.non_item_rows)
    assert not any("Deliver" in ln.as_written for ln in ex.lines)


@live
def test_live_email_history_reference_not_guessed(extracted):
    ex = extracted("rfq_01_email.txt")
    assert ex.customer_id == "C1003"
    assert len(ex.lines) == 5
    assert "needs_human_review" in find(ex, "last order").flags
    assert find(ex, "RL159429").ridgeline_part_number == "RL159429"


@live
def test_live_handwritten_the_usual(extracted):
    ex = extracted("rfq_04_handwritten.png")
    assert ex.customer_id == "C1004"
    assert "needs_human_review" in find(ex, "the usual").flags


@live
@pytest.mark.parametrize("name", sorted(p.name for p in RFQS.iterdir()))
def test_live_every_line_traceable(extracted, name):
    ex = extracted(name)
    assert ex.lines
    for ln in ex.lines:
        assert "source_not_found" not in ln.flags, json.dumps(ln.model_dump())
