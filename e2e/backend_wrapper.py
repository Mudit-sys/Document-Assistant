"""Run the real API against disposable storage, never the repository index."""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTECTED_DB = (REPO_ROOT / "faiss_index").resolve()
PROTECTED_DATASET = (REPO_ROOT / "dataset").resolve()


def refuse_repo_storage(configured: Path, protected: Path, label: str) -> None:
    resolved = configured.resolve()
    if resolved == protected or protected in resolved.parents or resolved in protected.parents:
        raise RuntimeError(
            f"E2E safety: {label} must be a disposable external directory, got {resolved}"
        )
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise RuntimeError(f"E2E safety: {label} must be outside the repository, got {resolved}")


temp_root = Path(tempfile.mkdtemp(prefix="rag-playwright-")).resolve()
db_path = temp_root / "faiss_index"
dataset_path = temp_root / "dataset"
refuse_repo_storage(db_path, PROTECTED_DB, "DB_PATH")
refuse_repo_storage(dataset_path, PROTECTED_DATASET, "DATASET_DIR")
db_path.mkdir()
dataset_path.mkdir()


def cleanup() -> None:
    shutil.rmtree(temp_root, ignore_errors=True)


atexit.register(cleanup)
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
run_marker = REPO_ROOT / "e2e" / ".integration-temp" / "run-id"
if run_marker.is_file():
    (temp_root / ".playwright-run").write_text(run_marker.read_text(encoding="utf-8"), encoding="utf-8")
os.environ["RENDER"] = "1"
os.environ["FRONTEND_ORIGINS"] = "http://127.0.0.1:5174,http://localhost:5174"

# app.config loads the repository .env; import it before checking credentials.
# These assignments intentionally precede every other application import:
# ingest.py imports these configuration values directly.
from app import config

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY is required for the real integration test.")

config.DB_PATH = str(db_path)
config.DATASET_DIR = str(dataset_path)
config.CORPUS_DIR = str(temp_root / "empty-corpus")
refuse_repo_storage(Path(config.DB_PATH), PROTECTED_DB, "DB_PATH")

from app.main import app
import uvicorn

if __name__ == "__main__":
    try:
        uvicorn.run(app, host="127.0.0.1", port=8080, log_level="info")
    finally:
        cleanup()
