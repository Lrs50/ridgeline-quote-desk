.PHONY: install lint format test test-live ingest extract match run eval all

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

# offline tests (Gemini mocked)
test:
	uv run pytest -q

# also runs the tests that call the real Gemini API (needs GEMINI_API_KEY in .env)
test-live:
	RUN_LIVE=1 uv run pytest -q

# make ingest                                       -> all RFQs in data/rfqs
# make ingest FILE=data/rfqs/rfq_03_tricounty.xlsx  -> just one file
ingest:
	uv run python -m ridgeline.ingestion $(FILE)

# make extract                                      -> all RFQs in data/rfqs
# make extract FILE=data/rfqs/rfq_06_messy.txt      -> just one file
extract:
	uv run python -m ridgeline.extraction $(FILE)

# make match                                        -> all RFQs (reuses cached extraction)
# make match FILE=data/rfqs/rfq_06_messy.txt        -> just one file
match:
	uv run python -m ridgeline.matching $(FILE)

# full pipeline from scratch for all 6 RFQs -> outputs/*.json (the deliverables)
run:
	uv run python -m ridgeline.matching --fresh

# make eval                -> every RFQ with an answer key (rfq_01-03) + total
# make eval RFQ=rfq_03     -> one RFQ (also: RFQ=03); rfq_04-06 show automatic checks only
eval:
	uv run python -m evaluation.evaluate $(RFQ)

all: lint test run eval
