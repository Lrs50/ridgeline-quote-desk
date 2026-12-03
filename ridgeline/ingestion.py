"""Ingestion layer: turn a raw RFQ file into text with provenance.

Every RFQ becomes an IngestedRFQ whose `content` is a list of text items,
each tagged with where in the source file it came from (page, sheet, ...).
No interpretation happens here; later layers parse the text.

Run:  uv run python -m ridgeline.ingestion [file_or_dir ...]   (default: data/rfqs)
"""

import datetime as dt
import sys
from pathlib import Path

import openpyxl
import pdfplumber
from google.genai import types

from ridgeline import llm
from ridgeline.objects import ContentItem, IngestedRFQ

RFQ_DIR = Path("data/rfqs")
OUT_DIR = Path("artifacts/ingested")

IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

OCR_PROMPT = (
    "Transcribe all text in this image verbatim, in reading order. "
    "Keep the original line breaks. Do not correct, interpret, summarize or reformat. "
    "Write [illegible] for anything you cannot read. Output only the transcription."
)


def read_txt(path: Path) -> list[ContentItem]:
    return [ContentItem(location="full text", text=path.read_text(encoding="utf-8"))]


def read_pdf(path: Path) -> list[ContentItem]:
    with pdfplumber.open(path) as pdf:
        return [
            ContentItem(location=f"page {i}", text=page.extract_text() or "")
            for i, page in enumerate(pdf.pages, start=1)
        ]


def _cell_to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return str(value).strip()


def read_xlsx(path: Path) -> list[ContentItem]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    items = []
    for ws in wb.worksheets:
        lines = []
        for row in ws.iter_rows(values_only=True):
            cells = [_cell_to_text(v) for v in row]
            if any(cells):
                lines.append(" | ".join(cells).rstrip(" |"))
        if lines:
            items.append(ContentItem(location=f"sheet {ws.title}", text="\n".join(lines)))
    wb.close()
    return items


def read_image(path: Path) -> list[ContentItem]:
    image = types.Part.from_bytes(data=path.read_bytes(), mime_type=IMAGE_MIME[path.suffix.lower()])
    return [ContentItem(location="image", text=llm.generate([image, OCR_PROMPT]))]


READERS = {".txt": read_txt, ".pdf": read_pdf, ".xlsx": read_xlsx}
READERS.update({ext: read_image for ext in IMAGE_MIME})


def ingest_file(path: str | Path) -> IngestedRFQ:
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported file type: {path.name}")
    return IngestedRFQ(rfq_id=path.stem, source_file=path.as_posix(), content=reader(path))


def render(rfq: IngestedRFQ) -> str:
    """Human-readable view of an ingested RFQ: every item, full text, with its location."""
    out = ["=" * 80, f"{rfq.rfq_id}   source: {rfq.source_file}   items: {len(rfq.content)}"]
    for item in rfq.content:
        out.append(f"--- [{item.location}] " + "-" * (70 - len(item.location)))
        out.append(item.text)
    return "\n".join(out)


def main(paths: list[str]) -> int:
    """Ingest the given files/dirs (default: data/rfqs), print them and save JSON."""
    files = []
    for p in map(Path, paths or [RFQ_DIR]):
        files += sorted(p.iterdir()) if p.is_dir() else [p]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for path in files:
        try:
            rfq = ingest_file(path)
        except Exception as exc:  # keep going; one bad file shouldn't stop the batch
            failures += 1
            print(f"{'=' * 80}\n{path.stem}   FAILED: {exc}\n")
            continue
        (OUT_DIR / f"{rfq.rfq_id}.json").write_text(rfq.model_dump_json(indent=2), encoding="utf-8")
        print(render(rfq) + "\n")
    print(f"{len(files) - failures}/{len(files)} ingested, JSON saved to {OUT_DIR.as_posix()}/")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
