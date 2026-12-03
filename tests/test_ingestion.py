from pathlib import Path

import pytest
from conftest import live

from ridgeline import ingestion
from ridgeline.ingestion import ingest_file
from ridgeline.objects import IngestedRFQ

RFQS = Path("data/rfqs")


def test_email_txt():
    rfq = ingest_file(RFQS / "rfq_01_email.txt")
    assert rfq.rfq_id == "rfq_01_email"
    assert rfq.source_file == "data/rfqs/rfq_01_email.txt"
    assert [i.location for i in rfq.content] == ["full text"]
    assert "6204-2RS" in rfq.content[0].text
    assert "Mesa Fabrication" in rfq.content[0].text


def test_pdf_one_item_per_page():
    rfq = ingest_file(RFQS / "rfq_02_clearwater.pdf")
    assert [i.location for i in rfq.content] == ["page 1"]
    text = rfq.content[0].text
    assert "Clearwater Bottling" in text
    for part in ["APX-BB-6206ZZ", "APX-FL-HE10", "APX-BV-SS100"]:
        assert part in text


def test_xlsx_rows_kept():
    rfq = ingest_file(RFQS / "rfq_03_tricounty.xlsx")
    assert [i.location for i in rfq.content] == ["sheet RFQ"]
    lines = rfq.content[0].text.splitlines()
    assert "NF-220418 | 3/4 brass ball valve FP | 15 | EA" in lines
    assert ' | same as above but 1/2" | 10 | EA | same spec as line 2' in lines
    assert any("Deliver to Plant 2" in line for line in lines)
    assert "15.0" not in rfq.content[0].text


@pytest.mark.parametrize(
    "name, snippet",
    [
        ("rfq_05_forwarded_chain.txt", "make the motor 5HP not 3"),
        ("rfq_06_messy.txt", "NF-778812 x 4"),
    ],
)
def test_txt_full_text_kept(name, snippet):
    path = RFQS / name
    rfq = ingest_file(path)
    assert rfq.content[0].text == path.read_text(encoding="utf-8")
    assert snippet in rfq.content[0].text


def test_image_with_mocked_gemini(monkeypatch):
    def fake_generate(contents, schema=None):
        assert contents[0].inline_data.mime_type == "image/png"
        return "10 x 6203 bearings"

    monkeypatch.setattr(ingestion.llm, "generate", fake_generate)

    rfq = ingest_file(RFQS / "rfq_04_handwritten.png")
    assert rfq.rfq_id == "rfq_04_handwritten"
    assert [i.location for i in rfq.content] == ["image"]
    assert rfq.content[0].text == "10 x 6203 bearings"


@live
def test_image_live_gemini():
    text = ingest_file(RFQS / "rfq_04_handwritten.png").content[0].text
    assert "Kowalski" in text
    assert "A48" in text


def test_unsupported_extension(tmp_path):
    bad = tmp_path / "rfq.docx"
    bad.write_text("x")
    with pytest.raises(ValueError):
        ingest_file(bad)


def test_json_round_trip():
    rfq = ingest_file(RFQS / "rfq_03_tricounty.xlsx")
    assert IngestedRFQ.model_validate_json(rfq.model_dump_json()) == rfq
