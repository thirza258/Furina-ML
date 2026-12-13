"""Service layer for the Data Science Studio.

Nothing in here imports Django models at module import time, so the statistical
and transformation functions stay testable on a bare DataFrame.
"""

from __future__ import annotations

from datascience.services.ingest import (
    SUPPORTED_EXTENSIONS,
    ingest_upload,
    normalize_dataframe,
    write_version,
)
from datascience.services.profiling import build_profile, quality_warnings

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ingest_upload",
    "normalize_dataframe",
    "write_version",
    "build_profile",
    "quality_warnings",
]