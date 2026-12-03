import os

import pytest
from dotenv import load_dotenv

load_dotenv()

# Tests that call the real Gemini API. Run with: make test-live
live = pytest.mark.skipif(
    not (os.getenv("RUN_LIVE") and os.getenv("GEMINI_API_KEY")),
    reason="live API test: set RUN_LIVE=1 and GEMINI_API_KEY",
)
