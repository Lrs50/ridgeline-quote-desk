from pathlib import Path

import pytest
from conftest import live

from check_submission import _validate_output
from ridgeline import matching
from ridgeline.matching import (
    Catalog,
    convert_unit,
    match_rfq,
    normalize,
    run_file,
    stub_rfq,
    to_output,
)
from ridgeline.objects import (
    ExtractedLine,
    ExtractedRFQ,
    LLMChoice,
    LLMChoices,
    MatchedRFQ,
)

CAT = Catalog()
RFQS = Path("data/rfqs")


def line(description, as_written=None, qty=1, unit="EA", part=None, rl=None, flags=()):
    return ExtractedLine(
        line=1,
        as_written=as_written or description,
        source_location="full text",
        quantity=qty,
        unit=unit,
        customer_part_number=part,
        description=description,
        ridgeline_part_number=rl,
        flags=list(flags),
        note=None,
    )


def run(*lines, llm_choices=None, monkeypatch=None):
    """Match lines as one RFQ. Without llm_choices the LLM must not be called."""
    numbered = [ln.model_copy(update={"line": i}) for i, ln in enumerate(lines, start=1)]

    def fake_generate(contents, schema=None):
        if llm_choices is None:
            raise AssertionError(f"LLM called unexpectedly:\n{contents[0]}")
        return LLMChoices(choices=llm_choices).model_dump_json()

    if monkeypatch:
        monkeypatch.setattr(matching.llm, "generate", fake_generate)
    ex = ExtractedRFQ(
        rfq_id="rfq_test",
        source_file="x.txt",
        customer_id="C1001",
        customer_name="Halvorsen Packaging",
        lines=numbered,
        non_item_rows=[],
    )
    return match_rfq(ex, CAT).lines


# --- normalize ------------------------------------------------------------------


def test_normalize_customer_and_catalog_agree():
    customer = normalize('Hex bolt, 1/2-13 x 2", grade 8')
    catalog = normalize("Hex cap screw 1/2-13 x 2 in, grade 8, yellow zinc, box of 100")
    assert {"1/2", "13", "2", "grade8", "screw"} <= set(customer) & set(catalog)


@pytest.mark.parametrize(
    "text, token",
    [
        ("Bolt, 3/8 x 1 1/2, grade 5", "1-1/2"),
        ("Bolt gr5", "grade5"),
        ('Flange gasket, 2", 150#', "150lb"),
        ("Gasket, flange, 2 in, 150 lb", "150lb"),
        ("Motor, 5 HP", "5hp"),
        ("Bearing, 6204-2RS", "2rs"),
        ("Chain, #40, 10 ft", "40"),
        ("Nitrile gloves, large", "l"),
    ],
)
def test_normalize_tokens(text, token):
    assert token in normalize(text)


# --- unit conversion --------------------------------------------------------------


def product(part):
    return CAT.products[part]


def test_unit_not_stated_uses_catalog_unit():  # rfq_01 "RL159429 x 3" -> 3 BX (10 ft box)
    # the unit is our assumption -> flagged so a human confirms it
    assert convert_unit(3, "EA", "RL159429 x 3", product("RL159429"))[:3] == (
        3,
        "BX",
        ["unit_assumed"],
    )


def test_unit_pail_is_one_catalog_each():  # rfq_03 PAIL -> EA (5 gallon pail)
    q, u, flags, _ = convert_unit(6, "PAIL", "NF-310077 | AW46 | 6 | PAIL", product("RL107944"))
    assert (q, u, flags) == (6, "EA", [])


def test_unit_pieces_to_boxes():  # rfq_06 "300 (we usually get boxes)" -> 3 BX of 100
    q, u, flags, notes = convert_unit(300, "EA", "bolts - 300 (boxes)", product("RL142504"))
    assert (q, u, flags) == (3, "BX", ["unit_converted"])
    assert "300 EA = 3 BX of 100" in notes[0]


def test_unit_pieces_to_boxes_rounds_up():
    q, u, flags, _ = convert_unit(250, "EA", "bolts 250 pcs", product("RL142504"))
    assert (q, u, flags) == (3, "BX", ["unit_conversion_rounded"])


def test_unit_not_stated_for_pack_product_is_assumed_pieces():  # "bolts - 300" != 300 boxes
    q, u, flags, _ = convert_unit(300, "EA", "bolts - 300", product("RL142504"))
    assert (q, u) == (3, "BX")
    assert "unit_assumed" in flags  # a guess -> review


def test_unit_unknown_quantity_not_converted():
    assert convert_unit(None, "BX", "gloves - a few boxes", product("RL153354"))[:2] == (
        None,
        "BX",
    )


# --- waterfall ------------------------------------------------------------------


def test_direct_ridgeline_number(monkeypatch):
    (m,) = run(line("Part RL159429", "RL159429 x 3", qty=3, rl="RL159429"), monkeypatch=monkeypatch)
    assert (m.ridgeline_part_number, m.match_method, m.confidence) == (
        "RL159429",
        "ridgeline_part_number",
        0.98,
    )
    assert (m.quantity, m.unit) == (3, "BX")
    assert m.needs_review and "review: customer gave no unit" in m.note  # part sure, unit not


def test_cross_reference(monkeypatch):
    (m,) = run(line("Ball bearing 6206 ZZ", part="APX-BB-6206ZZ"), monkeypatch=monkeypatch)
    assert (m.ridgeline_part_number, m.match_method, m.confidence) == (
        "RL178907",
        "cross_reference",
        0.95,
    )


def test_cross_reference_normalizes_part_number(monkeypatch):
    (m,) = run(line("Ball bearing", part="apx bb 6206zz"), monkeypatch=monkeypatch)
    assert m.ridgeline_part_number == "RL178907"


def test_cross_reference_discontinued_is_replaced(monkeypatch):  # rfq_02 line 3
    (m,) = run(line("Elbow JIC -08", part="APX-HF-JIC08-90", qty=25), monkeypatch=monkeypatch)
    assert m.ridgeline_part_number == "RL120374"
    assert "discontinued_replaced" in m.flags
    assert "RL150432 discontinued, replaced by RL120374" in m.note


def test_cross_reference_risk_note_lowers_confidence(monkeypatch):  # rfq_03 line 5
    (m,) = run(line("Flange gasket 3 in", part="NF-118204", qty=40), monkeypatch=monkeypatch)
    assert (m.ridgeline_part_number, m.confidence) == ("RL124050", 0.8)
    assert "cross_reference_caution" in m.flags and m.needs_review
    assert "check thickness" in m.note


def test_cross_reference_same_competitor_two_targets_is_flagged(monkeypatch):
    (m,) = run(line("Elbow, 3/8, push-in", part="NF-610338"), monkeypatch=monkeypatch)
    assert "cross_reference_conflict" in m.flags and m.needs_review
    assert m.confidence == 0.5
    assert m.ridgeline_part_number == "RL177128"  # the elbow, not the tubing roll
    assert "RL177128" in m.note and "RL107716" in m.note


def test_cross_reference_shared_target_is_noted_not_flagged(monkeypatch):  # rfq_02 line 2
    (m,) = run(line("V-belt B55", part="APX-VB-B55", qty=4), monkeypatch=monkeypatch)
    assert m.flags == [] and not m.needs_review
    assert "also cross-referenced from NF-266931" in m.note


@pytest.mark.parametrize(
    "description, part",
    [
        ("Bearing, 6204-2RS", "RL171482"),
        ("V-belt, A42", "RL112676"),
        ('Hex bolt, 1/2-13 x 2", grade 8', "RL165435"),
        ("Hydraulic return element, 10 micron, cellulose", "RL194646"),
        ("Motor, 5 HP, TEFC, 1800 rpm, 3 phase", "RL110322"),
        ("Bolt, 3/8 x 1-1/2, grade 5", "RL142504"),
        ("O-ring, 214, Buna-N", "RL165909"),
    ],
)
def test_description_match_without_llm(monkeypatch, description, part):
    (m,) = run(line(description), monkeypatch=monkeypatch)
    assert (m.ridgeline_part_number, m.match_method) == (part, "description")
    assert m.confidence >= matching.THRESHOLD


@pytest.mark.parametrize(
    "description, part, flag",
    [
        ("Chlorine residual test kit", "NF-999120", "not_carried"),  # rfq_03 line 8
        ("Forklift tire, 18x7-8", None, "not_carried"),  # rfq_06
        ("Equivalent of Northfield NF-778812", "NF-778812", "unknown_part_number"),  # rfq_06
    ],
)
def test_no_match(monkeypatch, description, part, flag):
    (m,) = run(line(description, part=part), monkeypatch=monkeypatch)
    assert m.ridgeline_part_number is None and m.match_method is None
    assert flag in m.flags and m.needs_review


def test_human_review_line_is_not_matched(monkeypatch):  # rfq_01 "same as last order"
    (m,) = run(line("Grease cartridge", flags=["needs_human_review"]), monkeypatch=monkeypatch)
    assert m.ridgeline_part_number is None and m.needs_review
    assert "possible:" in m.note


def test_llm_picks_among_candidates(monkeypatch):  # rfq_06 gloves: BM25 can't separate
    choices = [LLMChoice(line=1, choice="RL153354", reason="disposable box")]
    (m,) = run(line("Nitrile gloves, size L"), llm_choices=choices, monkeypatch=monkeypatch)
    assert (m.ridgeline_part_number, m.match_method) == ("RL153354", "llm")
    assert m.confidence in (matching.CONF_LLM_AGREES, matching.CONF_LLM_DIFFERS)
    # when in doubt, review: an LLM pick is a judgement call, never auto-approved
    assert m.confidence < matching.THRESHOLD and m.needs_review
    assert "review: part chosen by LLM" in m.note


def test_line_resolved_from_another_line_needs_review(monkeypatch):  # rfq_03 line 3
    resolved = line(
        'Ball valve, 1/2", brass, full port',
        ' | same as above but 1/2" | 10 | EA',
        qty=10,
        flags=["references_other_line"],
    )
    choices = [LLMChoice(line=1, choice="RL172063", reason="1/2 in brass full port")]
    (m,) = run(resolved, llm_choices=choices, monkeypatch=monkeypatch)
    assert m.ridgeline_part_number == "RL172063"
    assert m.needs_review
    assert "item resolved from another line" in m.note


def test_thread_change_needs_review(monkeypatch):  # rfq_05: LLM read the final values
    changed = line('Flange gasket, 2", 150#', qty=40, flags=["modified_in_thread"])
    (m,) = run(changed, monkeypatch=monkeypatch)
    assert m.ridgeline_part_number == "RL118373"
    assert m.needs_review and "later message in the thread" in m.note


def test_confident_plain_match_is_not_sent_to_review(monkeypatch):
    (m,) = run(line("Bearing, 6204-2RS", qty=20), monkeypatch=monkeypatch)
    assert not m.needs_review and "review:" not in (m.note or "")


@pytest.mark.parametrize("choice, flag", [("none", "not_carried"), ("ambiguous", None)])
def test_llm_none_or_ambiguous(monkeypatch, choice, flag):
    choices = [LLMChoice(line=1, choice=choice, reason="r")]
    (m,) = run(line("Nitrile gloves, size L"), llm_choices=choices, monkeypatch=monkeypatch)
    assert m.ridgeline_part_number is None and m.needs_review
    assert (flag or "needs_human_review") in m.flags


def test_llm_cannot_invent_a_part(monkeypatch):
    choices = [LLMChoice(line=1, choice="RL999999", reason="made up")]
    (m,) = run(line("Nitrile gloves, size L"), llm_choices=choices, monkeypatch=monkeypatch)
    assert m.ridgeline_part_number is None and "needs_human_review" in m.flags


def test_provenance_kept(monkeypatch):
    (m,) = run(line("Bolt, 3/8 x 1-1/2, grade 5", "bolts - 300", qty=300), monkeypatch=monkeypatch)
    assert m.source_location == "full text" and m.as_written == "bolts - 300"
    assert (m.customer_quantity, m.customer_unit) == (300, "EA")
    assert (m.quantity, m.unit) == (3, "BX")
    assert m.candidates


# --- deliverable format -------------------------------------------------------------


def test_output_passes_submission_checker(monkeypatch):
    lines = run(
        line("Part RL159429", "RL159429 x 3", qty=3, rl="RL159429"),
        line("Chlorine residual test kit"),
        monkeypatch=monkeypatch,
    )
    m = MatchedRFQ(
        rfq_id="rfq_01_email",
        source_file="x",
        customer_id="C1003",
        customer_name="Mesa Fabrication",
        lines=lines,
        non_item_rows=[],
    )
    out = to_output(m)
    assert _validate_output(out, "rfq_01_email") == ([], [])
    assert "source_location" not in out["lines"][0]


def test_stub_passes_submission_checker():
    out = to_output(stub_rfq("rfq_04_handwritten", "x.png", "OCR failed"))
    assert _validate_output(out, "rfq_04_handwritten") == ([], [])


def test_pipeline_failure_becomes_stub(monkeypatch):
    def boom(path, fresh=False):
        raise RuntimeError("no API key")

    monkeypatch.setattr(matching, "load_or_extract", boom)
    m = run_file(RFQS / "rfq_04_handwritten.png", CAT)
    assert m.lines[0].flags == ["stub"] and "no API key" in m.lines[0].note


# --- Live: full pipeline with real Gemini (make test-live) ----------------------------


@live
def test_live_rfq_02_cross_reference_and_discontinued():
    m = run_file(RFQS / "rfq_02_clearwater.pdf", CAT, fresh=True)
    parts = [ln.ridgeline_part_number for ln in m.lines]
    assert parts == ["RL178907", "RL125203", "RL120374", "RL194646", "RL131850", "RL185180"]
    assert "discontinued_replaced" in m.lines[2].flags


@live
def test_live_rfq_06_messy():
    m = run_file(RFQS / "rfq_06_messy.txt", CAT, fresh=True)
    by_text = {ln.as_written.split()[0].lower(): ln for ln in m.lines}
    bolts = by_text["bolts"]
    assert (bolts.ridgeline_part_number, bolts.quantity, bolts.unit) == ("RL142504", 3, "BX")
    assert by_text["forklift"].ridgeline_part_number is None
    assert "unknown_part_number" in by_text["nf-778812"].flags
    assert by_text["o-rings"].ridgeline_part_number == "RL165909"
    assert by_text["o-rings"].needs_review  # quantity missing


@live
@pytest.mark.parametrize("name", sorted(p.name for p in RFQS.iterdir()))
def test_live_every_output_is_valid(name):
    m = run_file(RFQS / name, CAT, fresh=True)
    assert m.lines[0].flags != ["stub"], m.lines[0].note
    assert _validate_output(to_output(m), m.rfq_id) == ([], [])
