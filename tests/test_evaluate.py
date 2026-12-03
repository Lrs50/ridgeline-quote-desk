import pytest

from evaluation.evaluate import compare, find_rfq, outcome, precision_recall, totals
from ridgeline.objects import MatchedLine, MatchedRFQ


def ours(part, qty=2, unit="EA", conf=0.95, flags=(), method="cross_reference") -> MatchedLine:
    return MatchedLine(
        line=1,
        as_written="x",
        quantity=qty,
        unit=unit,
        ridgeline_part_number=part,
        match_method=method if part else None,
        confidence=conf if part else None,
        needs_review=False,
        flags=list(flags),
        note=None,
        source_location="full text",
        description="x",
        customer_part_number=None,
        customer_quantity=qty,
        customer_unit=unit,
        candidates=[],
    )


def expected(part, qty=2, unit="EA", flags=(), method="cross_reference") -> dict:
    return {
        "as_written": "x",
        "quantity": qty,
        "unit": unit,
        "expected_part_number": part,
        "match_method": method if part else None,
        "flags": list(flags),
    }


def rfq(lines, customer="C1") -> MatchedRFQ:
    return MatchedRFQ(
        rfq_id="r",
        source_file="r.txt",
        customer_id=customer,
        customer_name=None,
        lines=lines,
        non_item_rows=[],
    )


def key(lines, customer="C1") -> dict:
    return {"customer_id": customer, "lines": lines}


@pytest.mark.parametrize(
    "part, conf, exp, result",
    [
        ("RL1", 0.9, "RL1", "ok"),
        ("RL2", 0.9, "RL1", "FP"),
        ("RL2", 0.9, None, "FP"),  # predicting a part where none is expected
        ("RL1", 0.5, "RL1", "review"),  # right part but below threshold: deferred
        (None, None, "RL1", "missed"),
        (None, None, None, "null"),  # correct abstention
    ],
)
def test_outcome(part, conf, exp, result):
    assert outcome(part, conf, exp, 0.8) == result


def test_all_correct():
    s = compare(rfq([ours("RL1"), ours("RL2")]), key([expected("RL1"), expected("RL2")]))["scores"]
    assert s["customer_correct"] and s["line_count_correct"]
    assert s["extraction"] == (2, 2) and s["part"] == (2, 2) and s["flags"] == (2, 2)
    assert precision_recall(s["matches"], 0.8)[:2] == (1.0, 1.0)


def test_wrong_part_and_quantity():
    s = compare(rfq([ours("RL9", qty=3)]), key([expected("RL1")]))["scores"]
    assert s["extraction"] == (0, 1) and s["part"] == (0, 1)
    assert precision_recall(s["matches"], 0.8)[:2] == (0.0, 0.0)


def test_missing_line_counts_against_us():
    result = compare(rfq([ours("RL1")]), key([expected("RL1"), expected("RL2")]))
    assert not result["scores"]["line_count_correct"]
    assert result["rows"][1]["ours"] is None
    assert precision_recall(result["scores"]["matches"], 0.8)[:2] == (1.0, 0.5)


def test_only_key_flags_are_compared():
    # our extra flags (substitute_ok) are fine; a missing not_carried is not
    s = compare(
        rfq([ours("RL1", flags=["substitute_ok"]), ours(None)]),
        key([expected("RL1"), expected(None, flags=["not_carried"])]),
    )["scores"]
    assert s["flags"] == (1, 2)


def test_totals_has_results_json_fields():
    s = compare(rfq([ours("RL1"), ours(None)]), key([expected("RL1"), expected(None)]))["scores"]
    results = totals([s])
    for k in ("threshold", "extraction_accuracy", "match_precision", "match_recall"):
        assert 0 <= results[k] <= 1
    assert results["additional_metrics"]["outcomes_at_threshold"]["null"] == 1
    metrics = results["additional_metrics"]
    assert "blocking flag" in metrics["review_policy"]
    assert 0 <= metrics["review_rate"] <= 1


@pytest.mark.parametrize("name", ["rfq_03", "03", "rfq_03_tricounty"])
def test_find_rfq(name):
    assert find_rfq(name).name == "rfq_03_tricounty.xlsx"


def test_find_rfq_unknown():
    with pytest.raises(ValueError, match="Options"):
        find_rfq("rfq_99")
