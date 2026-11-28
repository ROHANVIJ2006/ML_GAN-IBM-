"""Generate a PDF experiment report with ReportLab.

Produces a self-contained PDF with:
  • Cover page (experiment metadata, thresholds, timestamps)
  • Executive summary (feasible count, recommended config headline)
  • Configuration table (model, params, scores, feasible flag)
  • Limitations section (verbatim from experiment report payload)

The function `build_pdf` accepts the same `report_payload` dict that
`build_report_payload` in experiments.py returns and writes the bytes to a
BytesIO/file-like object (or returns bytes directly).
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_PAGE_W, _PAGE_H = A4
_MARGIN = 2.0 * cm

_BRAND = colors.HexColor("#1a56db")  # blue accent
_BRAND_LIGHT = colors.HexColor("#e8f0fe")
_GREEN = colors.HexColor("#14a44d")
_RED = colors.HexColor("#dc3545")
_GREY = colors.HexColor("#6c757d")


def _styles():
    s = getSampleStyleSheet()
    base = s["Normal"]
    return {
        "title": ParagraphStyle("title", parent=base, fontSize=22, leading=28, textColor=_BRAND, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base, fontSize=14, leading=18, textColor=_BRAND, spaceBefore=14, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base, fontSize=9, leading=13, spaceAfter=4),
        "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=11, textColor=_GREY),
        "warn": ParagraphStyle("warn", parent=base, fontSize=8.5, leading=12, textColor=colors.HexColor("#7f4f00")),
        "cell": ParagraphStyle("cell", parent=base, fontSize=7.5, leading=10),
        "cell_ok": ParagraphStyle("cell_ok", parent=base, fontSize=7.5, leading=10, textColor=_GREEN),
        "cell_bad": ParagraphStyle("cell_bad", parent=base, fontSize=7.5, leading=10, textColor=_RED),
    }


def _fmt(v, decimals: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


def build_pdf(report: dict[str, Any]) -> bytes:
    """Return PDF bytes for *report* (same dict as GET /api/experiments/{id}/report.json)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=_MARGIN,
        rightMargin=_MARGIN,
        topMargin=_MARGIN,
        bottomMargin=_MARGIN,
        title="PrivSynth Experiment Report",
        author="PrivSynth",
    )
    st = _styles()
    story = []

    # ── Cover ──────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("PrivSynth Experiment Report", st["title"]))
    story.append(HRFlowable(width="100%", thickness=2, color=_BRAND))
    story.append(Spacer(1, 0.3 * cm))

    exp_id = report.get("experiment_id", "—")
    gen_at = report.get("generated_at", datetime.now(timezone.utc).isoformat())
    ds = report.get("dataset", {})
    settings = report.get("settings", {})

    meta_rows = [
        ["Experiment ID", exp_id],
        ["Generated at", gen_at],
        ["Dataset", f"{ds.get('name', '—')} ({ds.get('rows', '?')} rows × {ds.get('cols', '?')} cols)"],
        ["Target column", ds.get("target", "—")],
        ["Strategy", settings.get("strategy", "—")],
        ["Budget (trials)", str(settings.get("budget", "—"))],
        ["Seeds", str(settings.get("seeds", "—"))],
        ["Device", settings.get("device", "—")],
        ["τ_u / τ_p / τ_r / τ_v",
         f"{_fmt(settings.get('tau_u'))} / {_fmt(settings.get('tau_p'))} / "
         f"{_fmt(settings.get('tau_r'))} / {_fmt(settings.get('tau_v'))}"],
    ]
    meta_table = Table(meta_rows, colWidths=[4.5 * cm, None])
    meta_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 12),
        ("TEXTCOLOR", (0, 0), (0, -1), _GREY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, _BRAND_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#dee2e6")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.4 * cm))

    # ── Executive summary ─────────────────────────────────────────────────
    story.append(Paragraph("Executive Summary", st["h2"]))
    total = report.get("total_configs", 0)
    feasible_n = report.get("feasible_configs", 0)
    rec = report.get("recommended")
    fin = report.get("final_confirmation")

    summary_lines = [
        f"<b>{total}</b> configurations evaluated; <b>{feasible_n}</b> met all four thresholds.",
    ]
    if rec:
        summary_lines.append(
            f"Recommended: <b>{rec.get('model', '?')}</b> "
            f"(utility={_fmt(rec.get('utility', {}).get('utility') if isinstance(rec.get('utility'), dict) else rec.get('utility'))}, "
            f"privacy_risk={_fmt(rec.get('privacy_risk'))})."
        )
    else:
        summary_lines.append("No feasible configuration was found in this experiment.")
    if fin:
        ff = feasible_n > 0 and fin.get("feasible", False)
        summary_lines.append(
            f"Final confirmation on untouched partitions: {'✓ feasible' if ff else '✗ not feasible'} "
            f"(utility={_fmt(fin.get('utility', {}).get('utility') if isinstance(fin.get('utility'), dict) else fin.get('utility'))})."
        )

    for line in summary_lines:
        story.append(Paragraph(line, st["body"]))
    story.append(Spacer(1, 0.3 * cm))

    # ── Configuration table ───────────────────────────────────────────────
    story.append(Paragraph("Configuration Results", st["h2"]))
    cfgs = report.get("configs", [])
    if cfgs:
        col_labels = ["#", "Model", "Stage", "Strategy", "Utility", "Privacy\nRisk", "Rare\nAUC", "Validity", "Fidelity", "Feasible", "Secs"]
        col_w = [0.5 * cm, 1.8 * cm, 1.2 * cm, 1.8 * cm, 1.4 * cm, 1.4 * cm, 1.2 * cm, 1.2 * cm, 1.2 * cm, 1.2 * cm, 1.2 * cm]

        rows = [col_labels]
        row_colors = [_BRAND]
        for i, c in enumerate(cfgs):
            ok = c.get("feasible", False)
            row_colors.append(_BRAND_LIGHT if ok else colors.white)
            utility_v = c.get("utility")
            if isinstance(utility_v, dict):
                utility_v = utility_v.get("utility")
            rows.append([
                str(i + 1),
                c.get("model", "?"),
                c.get("stage", "?"),
                c.get("strategy", "?"),
                _fmt(utility_v),
                _fmt(c.get("privacy_risk")),
                _fmt(c.get("rare_auc")),
                _fmt(c.get("validity") if not isinstance(c.get("validity"), dict) else c.get("validity", {}).get("validity")),
                _fmt(c.get("fidelity") if not isinstance(c.get("fidelity"), dict) else c.get("fidelity", {}).get("fidelity")),
                "✓" if ok else "✗",
                _fmt(c.get("seconds"), 1),
            ])

        tbl = Table(rows, colWidths=col_w, repeatRows=1)
        tbl_style = [
            ("BACKGROUND", (0, 0), (-1, 0), _BRAND),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("LEADING", (0, 0), (-1, -1), 10),
            ("ALIGN", (4, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#dee2e6")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]
        for row_i, row_color in enumerate(row_colors):
            if row_i == 0:
                continue
            tbl_style.append(("BACKGROUND", (0, row_i), (-1, row_i), row_color))
            # colour the feasible checkmark cell
            feasible_ok = cfgs[row_i - 1].get("feasible", False)
            tbl_style.append(("TEXTCOLOR", (9, row_i), (9, row_i), _GREEN if feasible_ok else _RED))
        tbl.setStyle(TableStyle(tbl_style))
        story.append(tbl)
    else:
        story.append(Paragraph("No configuration records.", st["body"]))

    story.append(Spacer(1, 0.4 * cm))

    # ── Limitations ───────────────────────────────────────────────────────
    story.append(Paragraph("Limitations & Disclaimers", st["h2"]))
    story.append(HRFlowable(width="100%", thickness=0.5, color=_GREY))
    story.append(Spacer(1, 0.2 * cm))
    for lim in report.get("limitations", []):
        story.append(Paragraph(f"• {lim}", st["warn"]))

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "Generated by PrivSynth — Custom Tabular Diffusion Baseline. "
        "No differential privacy guarantees unless DP accounting is explicitly enabled.",
        st["small"],
    ))

    doc.build(story)
    return buf.getvalue()
