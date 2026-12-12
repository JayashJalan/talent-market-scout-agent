# tests/conftest.py (dummy env, taaki CI bina real keys ke chale)
import os

for k in ["GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "MODEL_PLANNER", "MODEL_EXTRACTOR", "MODEL_FALLBACK"]:
    os.environ.setdefault(k, "test")