"""Analytical report composition and export.

Reports keep explicit references to the dataset versions, transformation
runs, statistical tests and saved charts they cite. Export is available as
Markdown, standalone HTML, DOCX, a Jupyter notebook and PDF. The notebook
carries executable loading code and the exact analysis parameters, which is
the practical test of reproducibility: someone else can rerun it.
"""

from __future__ import annotations

import datetime as dt
import html
import io
import json
import textwrap
import zipfile
from typing import Any, Iterable

from core.ml.io import json_safe


class ReportError(ValueError):
    """A user-correctable report problem."""


def _section_text(section: dict) -> str:
    body = section.get("body") or ""
    if isinstance(body, (dict, list)):
        return json.dumps(body, indent=2, ensure_ascii=False)
    return str(body)


def report_markdown(title: str, content: dict) -> str:
    metadata = content.get("metadata") or {}
    lines = [f"# {title}", ""]
    if metadata:
        generated = metadata.get("generated_at")
        if generated:
            lines.append(f"*Generated {generated} by Furina ML Data Science Studio.*")
        if metadata.get("project"):
            lines.append(f"*Project: {metadata['project']}*")
        lines.append("")
    for section in content.get("sections") or []:
        heading = section.get("title") or "Section"
        lines.extend([f"## {heading}", "", _section_text(section), ""])
        table = section.get("table")
        if table and table.get("columns"):
            lines.append("| " + " | ".join(str(column) for column in table["columns"]) + " |")
            lines.append("|" + "|".join("---" for _ in table["columns"]) + "|")
            for row in table.get("rows") or []:
                lines.append("| " + " | ".join(str(value) for value in row) + " |")
            lines.append("")
        if section.get("chart"):
            lines.append(f"*Chart: {section['chart'].get('title', 'saved chart')} "
                         f"({section['chart'].get('chart_type', 'chart')}). "
                         "Open the Visualization Studio for the interactive version.*")
            lines.append("")
    references = content.get("references") or {}
    if references:
        lines.extend(["## Reproducibility references", ""])
        for key, values in references.items():
            if isinstance(values, (list, tuple)):
                for value in values:
                    lines.append(f"- {key}: `{value}`")
            else:
                lines.append(f"- {key}: `{values}`")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _html_section(section: dict) -> str:
    parts = [f"<section><h2>{html.escape(str(section.get('title') or 'Section'))}</h2>"]
    body = _section_text(section)
    for paragraph in body.split("\n\n"):
        if paragraph.strip():
            parts.append(f"<p>{html.escape(paragraph.strip())}</p>")
    table = section.get("table")
    if table and table.get("columns"):
        parts.append("<table><thead><tr>")
        for column in table["columns"]:
            parts.append(f"<th>{html.escape(str(column))}</th>")
        parts.append("</tr></thead><tbody>")
        for row in table.get("rows") or []:
            parts.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>")
        parts.append("</tbody></table>")
    chart = section.get("chart")
    if chart:
        parts.append("<figure>")
        if isinstance(chart, dict) and chart.get("data"):
            try:
                from datascience.services.visualization import render_svg

                svg = render_svg(
                    {
                        "chart_type": chart.get("chart_type"),
                        "title": chart.get("title"),
                        "data": chart.get("data"),
                        "configuration": chart.get("configuration") or {},
                    }
                )
                import base64

                encoded = base64.b64encode(svg).decode("ascii")
                parts.append(
                    f'<img alt="{html.escape(str(chart.get("title") or "Chart"))}" '
                    f'src="data:image/svg+xml;base64,{encoded}" style="max-width:100%;height:auto">'
                )
            except Exception:  # noqa: BLE001 - a report must still export if a chart cannot render
                parts.append("<p><em>Interactive chart data is included in the report record; "
                              "open the Visualization Studio to view it.</em></p>")
        parts.append(
            f"<figcaption>{html.escape(str(chart.get('title') or chart.get('chart_type') or 'Chart'))}"
            "</figcaption></figure>"
        )
    parts.append("</section>")
    return "\n".join(parts)


def report_html(title: str, content: dict) -> str:
    metadata = content.get("metadata") or {}
    sections = "\n".join(_html_section(section) for section in content.get("sections") or [])
    references = content.get("references") or {}
    reference_items = []
    for key, values in references.items():
        if not isinstance(values, (list, tuple)):
            values = [values]
        for value in values:
            reference_items.append(f"<li>{html.escape(str(key))}: <code>{html.escape(str(value))}</code></li>")
    reference_html = (
        "<section><h2>Reproducibility references</h2><ul>" + "".join(reference_items) + "</ul></section>"
        if reference_items
        else ""
    )
    generated = html.escape(str(metadata.get("generated_at") or ""))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: light; }}
body {{ max-width: 52rem; margin: 3rem auto; padding: 0 1.25rem; font: 16px/1.65 Georgia, "Times New Roman", serif; color: #1A1815; background: #FAF9F6; }}
h1 {{ font-size: 2.2rem; line-height: 1.15; border-bottom: 1px solid #D8D3C7; padding-bottom: .6rem; }}
h2 {{ font-size: 1.35rem; margin-top: 2.2rem; border-bottom: 1px solid #D8D3C7; padding-bottom: .3rem; }}
.meta {{ color: #5A544B; font-size: .85rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font: .85rem/1.4 -apple-system, "Segoe UI", sans-serif; }}
th, td {{ border: 1px solid #D8D3C7; padding: .45rem .6rem; text-align: left; }}
th {{ background: #F2F0EA; }}
code {{ font: .85em ui-monospace, Menlo, Consolas, monospace; background: #F2F0EA; padding: .1rem .25rem; }}
figure {{ margin: 1.5rem 0; padding: 1rem; border: 1px solid #D8D3C7; background: #FFFFFF; }}
figcaption {{ color: #5A544B; font-size: .85rem; }}
footer {{ margin-top: 3rem; border-top: 1px solid #D8D3C7; padding-top: 1rem; color: #5A544B; font-size: .8rem; }}
</style>
</head>
<body>
<header><h1>{html.escape(title)}</h1>
<p class="meta">Generated {generated} by Furina ML Data Science Studio. This report is descriptive analysis, not professional advice.</p></header>
{sections}
{reference_html}
<footer>Every numerical result in this report came from an executed analysis against a specific, immutable dataset version. Referenced identifiers are listed above so the analysis can be reproduced.</footer>
</body>
</html>"""


# --------------------------------------------------------------------------- #
# DOCX
# --------------------------------------------------------------------------- #
def _xml_escape(value: Any) -> str:
    return html.escape(str(value), quote=False)


def _docx_paragraph(text: str, *, heading: bool = False) -> str:
    style = '<w:pPr><w:pStyle w:val="Heading1"/></w:pPr>' if heading else ""
    runs = []
    for line in str(text).split("\n"):
        runs.append(f"<w:r><w:t xml:space=\"preserve\">{_xml_escape(line)}</w:t></w:r>")
    return f"<w:p>{style}{''.join(runs)}</w:p>"


def report_docx(title: str, content: dict) -> bytes:
    body = [_docx_paragraph(title, heading=True)]
    metadata = content.get("metadata") or {}
    if metadata.get("generated_at"):
        body.append(_docx_paragraph(f"Generated {metadata['generated_at']} by Furina ML Data Science Studio."))
    for section in content.get("sections") or []:
        body.append(_docx_paragraph(str(section.get("title") or "Section"), heading=True))
        for paragraph in _section_text(section).split("\n\n"):
            if paragraph.strip():
                body.append(_docx_paragraph(paragraph.strip()))
        table = section.get("table")
        if table and table.get("columns"):
            rows = [table["columns"], *[list(row) for row in table.get("rows") or []]]
            table_xml = ["<w:tbl><w:tblPr><w:tblBorders>"]
            for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
                table_xml.append(
                    f'<w:{edge} w:val="single" w:sz="4" w:space="0" w:color="D8D3C7"/>'
                )
            table_xml.append("</w:tblBorders></w:tblPr>")
            for row in rows:
                table_xml.append("<w:tr>")
                for value in row:
                    table_xml.append(
                        "<w:tc><w:tcPr><w:tcW w:w=\"2400\" w:type=\"dxa\"/></w:tcPr>"
                        f"<w:p><w:r><w:t xml:space=\"preserve\">{_xml_escape(value)}</w:t></w:r></w:p></w:tc>"
                    )
                table_xml.append("</w:tr>")
            table_xml.append("</w:tbl>")
            body.append("".join(table_xml))
    references = content.get("references") or {}
    if references:
        body.append(_docx_paragraph("Reproducibility references", heading=True))
        for key, values in references.items():
            if not isinstance(values, (list, tuple)):
                values = [values]
            for value in values:
                body.append(_docx_paragraph(f"{key}: {value}"))

    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        + "".join(body)
        + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" '
        'w:bottom="1134" w:left="1134"/></w:sectPr>'
        "</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>'
        '<w:rPr><w:rFonts w:ascii="Georgia" w:hAnsi="Georgia"/><w:sz w:val="22"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="Heading 1"/>'
        '<w:pPr><w:spacing w:before="320" w:after="120"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>'
        "</w:styles>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("word/document.xml", document)
        archive.writestr("word/styles.xml", styles)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Notebook
# --------------------------------------------------------------------------- #
def report_notebook(title: str, content: dict, *, notebook_name: str = "analysis") -> dict:
    cells: list[dict] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"# {title}\n", "\n", "*Generated by Furina ML Data Science Studio.*\n"],
        }
    ]
    references = content.get("references") or {}
    versions = references.get("dataset_versions") or []
    if versions:
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Reproduce the data\n",
                    "\n",
                    "Download the referenced dataset version from the Studio, then set its path here.\n",
                ],
            }
        )
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    f"DATASET_VERSION = {str(versions[0])!r}\n",
                    "DATA_PATH = 'dataset.csv'  # replace with the downloaded file\n",
                    "df = pd.read_csv(DATA_PATH)\n",
                    "df.shape\n",
                ],
            }
        )
    for section in content.get("sections") or []:
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"## {section.get('title') or 'Section'}\n", "\n", _section_text(section) + "\n"],
            }
        )
        analysis = section.get("analysis")
        if analysis:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": [
                        "import json\n",
                        f"analysis = json.loads({json.dumps(json.dumps(analysis), ensure_ascii=False)})\n",
                        "analysis.get('result', analysis)\n",
                    ],
                }
            )
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Reproducibility note\n",
                "\n",
                "Every statistic above came from an executed analysis. Re-run it against the same dataset version before reusing the conclusions.\n",
            ],
        }
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "furina": {"notebook_name": notebook_name, "references": references},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def report_pdf(title: str, content: dict) -> bytes:
    """Render a text-first PDF with matplotlib.

    Charts are intentionally omitted from this basic PDF export if rendering
    them would fail; the interactive HTML is the complete visual artifact.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        lines: list[tuple[str, bool]] = [(title, True)]
        metadata = content.get("metadata") or {}
        if metadata.get("generated_at"):
            lines.append((f"Generated {metadata['generated_at']} by Furina ML Data Science Studio.", False))
        lines.append(("", False))
        for section in content.get("sections") or []:
            lines.append((str(section.get("title") or "Section"), True))
            for paragraph in _section_text(section).split("\n\n"):
                lines.extend((chunk, False) for chunk in textwrap.wrap(paragraph.strip(), width=95) or [""])
            lines.append(("", False))

        page_lines = 42
        for start in range(0, max(1, len(lines)), page_lines):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.patch.set_facecolor("#FAF9F6")
            axes = figure.add_axes([0.09, 0.06, 0.82, 0.88])
            axes.axis("off")
            y = 0.98
            for text, heading in lines[start : start + page_lines]:
                if text:
                    axes.text(
                        0,
                        y,
                        text,
                        va="top",
                        ha="left",
                        fontsize=14 if heading else 9,
                        fontweight="bold" if heading else "normal",
                        family="serif",
                        color="#1A1815",
                        wrap=True,
                    )
                y -= 0.055 if heading else 0.023
            pdf.savefig(figure, facecolor=figure.get_facecolor())
            plt.close(figure)

        # Charts are rendered from the same stored data the Studio uses. A
        # chart type without a server renderer is skipped, not replaced by an
        # invented image.
        for section in content.get("sections") or []:
            chart = section.get("chart")
            if not isinstance(chart, dict) or not chart.get("data"):
                continue
            try:
                from datascience.services.visualization import render_png
                import matplotlib.image as mpimg

                png = render_png(
                    {
                        "chart_type": chart.get("chart_type"),
                        "title": chart.get("title"),
                        "data": chart.get("data"),
                        "configuration": chart.get("configuration") or {},
                    },
                    width=10,
                    height=6,
                )
                image = mpimg.imread(io.BytesIO(png))
                figure = plt.figure(figsize=(8.27, 6.2))
                axes = figure.add_axes([0.02, 0.02, 0.96, 0.9])
                axes.axis("off")
                axes.imshow(image)
                axes.set_title(str(chart.get("title") or "Chart"), fontsize=12)
                pdf.savefig(figure, facecolor="#FAF9F6")
                plt.close(figure)
            except Exception:  # noqa: BLE001 - a PDF must still export if one chart cannot render
                continue
    return buffer.getvalue()


def export_report(title: str, content: dict, export_format: str) -> tuple[bytes, str, str]:
    """Return ``(bytes, media_type, extension)`` for one export format."""
    export_format = str(export_format or "html").lower()
    content = json_safe(content)
    if export_format == "markdown":
        return report_markdown(title, content).encode("utf-8"), "text/markdown", "md"
    if export_format == "html":
        return report_html(title, content).encode("utf-8"), "text/html", "html"
    if export_format == "docx":
        return (
            report_docx(title, content),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        )
    if export_format == "ipynb":
        return (
            json.dumps(report_notebook(title, content), ensure_ascii=False, indent=2).encode("utf-8"),
            "application/x-ipynb+json",
            "ipynb",
        )
    if export_format == "pdf":
        return report_pdf(title, content), "application/pdf", "pdf"
    raise ReportError("export_format must be html, markdown, pdf, docx or ipynb.")


# --------------------------------------------------------------------------- #
# Automatic composition
# --------------------------------------------------------------------------- #
def auto_compose(project, *, version=None, analysis_ids: Iterable[str] | None = None, include=None) -> dict:
    """Compose report sections from the project's stored analyses.

    Imports models locally so this module stays importable outside Django for
    the pure export functions.
    """
    from datascience.models import AnalysisSession, DataScienceReport, VisualizationArtifact

    include = set(include or ["overview", "quality", "statistics", "charts", "references"])
    sections: list[dict] = []
    references: dict[str, Any] = {"project": str(project.pk)}
    if project.research_question:
        sections.append(
            {
                "id": "research-question",
                "title": "Research question",
                "body": project.research_question,
            }
        )
    if version is None:
        dataset = project.datasets.order_by("-updated_at").first()
        version = dataset.latest_version if dataset else None
    if version is None:
        raise ReportError("This project has no dataset version to report on.")
    references["dataset_versions"] = [str(version.pk)]
    profile = getattr(version, "profile", None)
    if "overview" in include:
        sections.append(
            {
                "id": "dataset",
                "title": "Dataset",
                "body": (
                    f"Dataset: {version.dataset.name}, version {version.version}. "
                    f"{version.row_count:,} rows x {version.column_count:,} columns. "
                    f"SHA-256 checksum: {version.checksum}."
                ),
            }
        )
    if "quality" in include and profile:
        summary = (profile.quality_report or {}).get("summary", {})
        warnings = (profile.quality_report or {}).get("warnings", [])
        body = (
            f"The profile found {summary.get('missing_cells', 0):,} missing cells "
            f"({summary.get('missing_pct', 0)}%), {summary.get('duplicate_rows', 0):,} duplicate rows, "
            f"and a quality score of {summary.get('quality_score', 'unknown')}/100. "
            f"{len(warnings)} diagnostic(s) are recorded in the appendix."
        )
        sections.append({"id": "data-quality", "title": "Data quality", "body": body})
    query = AnalysisSession.objects.filter(project=project, status="completed")
    if analysis_ids:
        query = query.filter(pk__in=list(analysis_ids))
    analyses = list(query.select_related("result").order_by("created_at")[:50])
    if analyses:
        references["analyses"] = [str(analysis.pk) for analysis in analyses]
    if "statistics" in include:
        methodology = (
            f"{len(analyses)} completed analysis session(s) were executed against the cited "
            f"dataset version. Types: "
            + (", ".join(sorted({analysis.analysis_type for analysis in analyses})) or "none")
            + ". Each session stored its configuration, duration and output."
        )
        sections.append({"id": "methodology", "title": "Methodology", "body": methodology})
        analysis_sections = []
        for analysis in analyses:
            if analysis.analysis_type in {"descriptive", "hypothesis_test", "correlation", "distribution"}:
                result = getattr(analysis, "result", None)
                output = result.output if result else {}
                summary = output.get("interpretation") or output.get("overview") or ""
                analysis_sections.append(
                    {
                        "id": f"analysis-{analysis.pk}",
                        "title": f"{analysis.analysis_type.replace('_', ' ').title()} ({analysis.created_at.date().isoformat()})",
                        "body": summary if isinstance(summary, str) else json.dumps(summary, indent=2),
                        "analysis": output,
                    }
                )
        if analysis_sections:
            sections.extend(analysis_sections)
            findings = []
            for analysis in analyses:
                result = getattr(analysis, "result", None)
                output = result.output if result else {}
                interpretation = output.get("interpretation") if isinstance(output, dict) else None
                if isinstance(interpretation, str) and interpretation.strip():
                    findings.append(interpretation.strip())
            if findings:
                sections.append(
                    {
                        "id": "key-findings",
                        "title": "Key findings (from executed analyses)",
                        "body": "\n\n".join(findings[:6]),
                    }
                )
        else:
            sections.append(
                {
                    "id": "statistics",
                    "title": "Statistical analysis",
                    "body": "No completed statistical analysis is attached to this report yet.",
                }
            )
    if "charts" in include:
        charts = VisualizationArtifact.objects.filter(project=project).order_by("created_at")[:20]
        if charts:
            references["visualizations"] = [str(chart.pk) for chart in charts]
            for chart in charts:
                sections.append(
                    {
                        "id": f"chart-{chart.pk}",
                        "title": f"Visualization: {chart.title}",
                        "body": (
                            f"A saved {chart.chart_type.replace('_', ' ')} chart computed from the cited "
                            "dataset version. The note below records the chart's own caveat."
                        ),
                        "chart": {
                            "id": str(chart.pk),
                            "title": chart.title,
                            "chart_type": chart.chart_type,
                            "configuration": chart.configuration,
                            "data": chart.data,
                            "notes": chart.notes,
                        },
                    }
                )
    if profile:
        warnings = (profile.quality_report or {}).get("warnings", [])
        if warnings:
            sections.append(
                {
                    "id": "appendix-quality",
                    "title": "Appendix: data-quality diagnostics",
                    "body": "These are the stored profile findings, not conclusions. A warning describes the data; it does not decide what analysis is appropriate.",
                    "table": {
                        "columns": ["Severity", "Column", "Finding"],
                        "rows": [
                            [
                                str(warning.get("severity")),
                                str(warning.get("column") or "dataset"),
                                str(warning.get("message")),
                            ]
                            for warning in warnings[:60]
                        ],
                    },
                }
            )
    sections.append(
        {
            "id": "limitations",
            "title": "Limitations",
            "body": (
                "This report describes the supplied data. It does not establish causation, "
                "and it cannot correct for sampling bias that was present before the data arrived. "
                "Statistical uncertainty is reported where calculated; practical importance requires "
                "subject-matter judgement."
            ),
        }
    )
    sections.append(
        {
            "id": "recommendations",
            "title": "Recommended next steps",
            "body": (
                "Confirm the data-generating process, repeat the key analyses on an independent sample "
                "where possible, and record any transformation before drawing conclusions. "
                "If a decision depends on a causal claim, design a study that can support it."
            ),
        }
    )
    if "references" in include:
        references["generated_by"] = "Furina ML Data Science Studio"
    report_title = f"{project.name} — analytical report"
    existing = DataScienceReport.objects.filter(project=project).count()
    if existing:
        report_title = f"{project.name} — analytical report {existing + 1}"
    return json_safe(
        {
            "title": report_title,
            "content": {
                "sections": sections,
                "metadata": {
                    "project": project.name,
                    "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
                "references": references,
            },
        }
    )