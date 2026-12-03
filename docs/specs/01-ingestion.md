# Spec 01: Ingestion

First layer of the RFQ pipeline. It turns each raw RFQ file in `data/rfqs/` into one
standard Pydantic object. The object holds **text only** and always records **where each
piece of text came from**. Ingestion doesn't interpret anything: parsing line items is the
next layer's job.

## Model

```python
class ContentItem(BaseModel):
    location: str  # where in the file: "page 1", "sheet RFQ", "full text", "image"
    text: str


class IngestedRFQ(BaseModel):
    rfq_id: str  # file stem, e.g. "rfq_02_clearwater"
    source_file: str  # e.g. "data/rfqs/rfq_02_clearwater.pdf"
    content: list[ContentItem]
```

## Rules per format

| Format              | Library                                                     | Items                                                                                                                                                                      |
| ------------------- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `.txt`            | built-in                                                    | 1 item, `location="full text"`, the file as-is                                                                                                                           |
| `.pdf`            | pdfplumber                                                  | 1 item per page, `location="page N"`, `page.extract_text()`                                                                                                            |
| `.xlsx`           | openpyxl (`data_only=True`)                               | 1 item per sheet, `location="sheet <name>"`. Each non-empty row becomes one line with cells joined by `\|` (`None` → empty, `15.0` → `15`, dates in ISO format) |
| `.png/.jpg/.jpeg` | Gemini (`GEMINI_API_KEY`, `GEMINI_MODEL` from `.env`) | 1 item, `location="image"`, verbatim transcription (temperature 0)                                                                                                       |

- Unsupported extensions raise `ValueError`.
- Ingestion never reads `data/answer_key/`.
- A batch run keeps going when one file fails, reports the failure, and exits with code 1.

## Code

- `ridgeline/ingestion.py`: the models, `ingest_file(path)`, and one reader per format.
- `tests/test_ingestion.py`: one test per RFQ file. Gemini is mocked. The live OCR test
  runs only when `GEMINI_API_KEY` and `RUN_LIVE_OCR=1` are set.

## Running

```
make install   # uv sync
make lint      # ruff check + format check
make test      # pytest
make ingest    # ingest data/rfqs -> artifacts/ingested/*.json and print a preview
make all       # lint + test + ingest
```
