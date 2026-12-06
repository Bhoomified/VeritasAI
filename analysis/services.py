"""Backward-compatible service facade (Phase-1 API) over the orchestrator."""
from .orchestrator import run, submit  # noqa: F401
from .security import sha256_file  # noqa: F401


def run_analysis(record):
    run(record.pk)
    record.refresh_from_db()
    return record
