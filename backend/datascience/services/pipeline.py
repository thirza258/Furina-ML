"""Pipeline execution: a saved recipe becomes a new immutable version."""

from __future__ import annotations

from typing import Any

from datascience.services.wrangling import WranglingError, apply_pipeline, preview_frame


def execute(
    version,
    steps: list[dict],
    *,
    loader=None,
    preview: bool = True,
    limit: int = 100,
) -> dict:
    """Run a recipe against a version and return a preview plus execution log."""
    frame = version.load_dataframe()
    result, log, warnings = apply_pipeline(frame, steps, {"load_version": loader})
    payload = {
        "steps": log,
        "warnings": warnings,
        "rows_before": int(len(frame)),
        "rows_after": int(len(result)),
        "columns_before": int(frame.shape[1]),
        "columns_after": int(result.shape[1]),
        "checksum_before": version.checksum,
    }
    if preview:
        payload["preview"] = preview_frame(result, limit)
    return payload, result


def execute_and_save(
    version,
    steps: list[dict],
    *,
    dataset,
    pipeline=None,
    loader=None,
    user=None,
    notes: str = "",
) -> tuple[Any, dict]:
    """Apply a recipe and persist the result as a new version.

    The source version is never modified. ``parent`` records the exact input,
    and the recipe is stored on the new version, so either side of the change
    can be reproduced.
    """
    from datascience.services.ingest import write_version

    payload, result = execute(version, steps, loader=loader, preview=True)
    output = write_version(
        dataset,
        result,
        source_type="transformed",
        parent=version,
        recipe={"steps": steps, "source_version": str(version.pk), "pipeline": str(pipeline.pk) if pipeline else None},
        notes=notes or f"Transformed from version {version.version}.",
        created_by=user,
    )
    payload["output_version"] = {
        "id": str(output.pk),
        "version": output.version,
        "rows": output.row_count,
        "columns": output.column_count,
        "checksum": output.checksum,
    }
    return output, payload