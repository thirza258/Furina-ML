"""The optional Data Science Assistant.

Safeguards are enforced here, not merely promised in a prompt:

* the context is assembled on the server from stored profiles, executed
  analyses and saved chart metadata;
* raw dataset rows, sample values and chart point arrays are never included;
* the prompt instructs the model to use only supplied numbers, to label
  interpretations as interpretations, and never to present correlation as
  causation;
* if no OpenRouter key is configured the feature reports itself as off.

The assistant cannot execute code or change the project. Generated code is
returned as text for inspection, never run automatically.
"""

from __future__ import annotations

import json
from typing import Any

from django.conf import settings

from core import assistant as core_assistant

MAX_CONTEXT_CHARS = 12_000
MAX_COLUMNS_IN_CONTEXT = 50

_SYSTEM_PROMPT = """You are the Data Science Assistant inside Furina ML's Data Science Studio.

The Studio is a real analysis environment. The user can:
- import datasets (CSV, TSV, Excel, JSON, JSONL, Parquet, Feather, SQLite, ZIP);
- profile columns, inspect data quality and run exploratory analysis;
- calculate descriptive statistics, probability distributions, correlation and hypothesis tests;
- build transformation pipelines, charts and reports;
- use a restricted Python Lab and an isolated notebook server.

What you may say:
- Explain a statistic, a test, a chart or a data-quality warning that is present in the context.
- Suggest an appropriate next analysis or visualisation and say why.
- Point out assumptions that need checking and what would happen if they fail.
- Help debug Python, Pandas, SQL or plotting code. Show code in a fenced block; the user must inspect it before running anything.
- Draft report prose from the supplied observations.

What you must not do:
- Never invent a number, a column name, a test result, a p-value or a chart. If a value is not in the context, say the Studio has not calculated it.
- Never claim that a correlation, group difference or regression shows causation. Use language such as "associated with" and name plausible alternative explanations.
- Never present an automatic warning as a proven defect.
- Never describe the user's data as if you had seen its rows: you receive metadata and executed results only.
- Never give professional financial, clinical or legal advice. For finance and healthcare data, keep the analysis educational.
- Never reduce a result to "significant / not significant". Discuss effect size, uncertainty, design and practical importance.

Keep answers concise: usually two or three short paragraphs. Use precise statistical language and define a term when the user seems new to it.
"""


class AssistantUnavailable(ValueError):
    """The assistant is not configured or the request cannot be answered."""


def is_configured() -> bool:
    return core_assistant.is_configured()


def _truncate(value: Any, limit: int = 2000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text[:limit] + ("…" if len(text) > limit else "")


def profile_context(profile) -> str:
    """Column metadata only: no sample values and no rows."""
    if profile is None:
        return "No dataset profile is available."
    quality = profile.quality_report or {}
    summary = quality.get("summary") or {}
    lines = [
        f"Dataset profile: {summary.get('rows', 0)} rows x {summary.get('columns', 0)} columns.",
        f"Missing cells: {summary.get('missing_cells', 0)} ({summary.get('missing_pct', 0)}%).",
        f"Duplicate rows: {summary.get('duplicate_rows', 0)}. Quality score: {summary.get('quality_score', 'unknown')}/100.",
        "Columns (name | kind | missing | distinct | flags):",
    ]
    for column in (profile.column_statistics or [])[:MAX_COLUMNS_IN_CONTEXT]:
        flags = []
        if column.get("possible_identifier"):
            flags.append("possible identifier")
        if column.get("high_cardinality"):
            flags.append("high cardinality")
        if column.get("looks_like_date"):
            flags.append("date-like")
        if column.get("is_constant"):
            flags.append("constant")
        lines.append(
            "  {name} | {kind} | {missing} missing | {unique} distinct{flags}".format(
                name=column.get("name"),
                kind=column.get("kind"),
                missing=column.get("missing", 0),
                unique=column.get("unique", 0),
                flags=" | " + ", ".join(flags) if flags else "",
            )
        )
    hidden = len(profile.column_statistics or []) - MAX_COLUMNS_IN_CONTEXT
    if hidden > 0:
        lines.append(f"  ... and {hidden} more columns not listed here")
    warnings = (quality.get("warnings") or [])[:12]
    if warnings:
        lines.append("Recorded quality warnings:")
        for warning in warnings:
            lines.append(
                f"  - [{warning.get('severity')}] {warning.get('column') or 'dataset'}: {warning.get('message')}"
            )
    return "\n".join(lines)


def analysis_context(analysis) -> str:
    """A stored analysis result, without chart point arrays or raw rows."""
    if analysis is None:
        return "No analysis has been executed yet."
    result = getattr(analysis, "result", None)
    output = dict(result.output) if result else {}
    for key in (
        "points",
        "rows",
        "data",
        "values_preview",
        "table",
        "matrix",
        "p_values",
        "plot",
        "histogram",
        "density",
        "qq",
        "sample",
    ):
        output.pop(key, None)
    return "\n".join(
        [
            f"Most recent {analysis.analysis_type.replace('_', ' ')} analysis:",
            f"  status: {analysis.status}, executed against dataset version {analysis.version_id}.",
            f"  configuration: {_truncate(analysis.configuration, 2000)}",
            f"  result summary: {_truncate(output, 7000)}",
        ]
    )


def chart_context(charts) -> str:
    if not charts:
        return ""
    lines = ["Saved charts in this project:"]
    for chart in charts[:10]:
        lines.append(
            f"  - {chart.title}: {chart.chart_type}; configuration {_truncate(chart.configuration, 500)}"
        )
    return "\n".join(lines)


def build_prompt(*, profile=None, analysis=None, charts=None, project=None) -> str:
    blocks = [_SYSTEM_PROMPT, "", "--- Current project context ---"]
    if project is not None:
        blocks.append(f"Project: {project.name}")
        if project.research_question:
            blocks.append(f"Research question: {project.research_question}")
    blocks.append(profile_context(profile))
    blocks.append(analysis_context(analysis))
    chart_metadata = chart_context(charts)
    if chart_metadata:
        blocks.append(chart_metadata)
    prompt = "\n".join(blocks)
    if len(prompt) > MAX_CONTEXT_CHARS:
        prompt = prompt[:MAX_CONTEXT_CHARS] + "\n[Context truncated to the server's limit.]"
    return prompt


def ask(history: list[dict[str, str]], *, profile=None, analysis=None, charts=None, project=None) -> dict:
    if not is_configured():
        raise AssistantUnavailable(
            "The Data Science Assistant is not configured on this server. "
            "Set OPENROUTER_API_KEY to switch it on."
        )
    clean = core_assistant.sanitize_history(history)
    if not clean:
        raise AssistantUnavailable("Ask a question and the assistant will answer it.")
    prompt = build_prompt(profile=profile, analysis=analysis, charts=charts, project=project)
    try:
        reply = core_assistant.ask(prompt, clean)
    except core_assistant.AssistantNotConfigured as exc:
        raise AssistantUnavailable(str(exc)) from None
    except core_assistant.AssistantError as exc:
        raise AssistantUnavailable(str(exc)) from None
    return {
        "reply": reply,
        "context": {
            "dataset_columns": len(getattr(profile, "column_statistics", []) or []),
            "analysis": getattr(analysis, "analysis_type", None),
            "sent_rows": 0,
            "note": "Only column metadata and executed summary results leave this server; no dataset rows are sent.",
        },
        "model": getattr(settings, "OPENROUTER_MODEL", ""),
    }