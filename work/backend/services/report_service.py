"""
report_service.py
Generates a professional multi-section PDF EDA report using reportlab,
with charts rendered through matplotlib (Agg backend, no display needed).

Sections: Dataset Information, Statistics, Visualizations, Insights, Conclusion.
"""

import os
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
)

PRIMARY = colors.HexColor("#3b82f6")
DARK = colors.HexColor("#1e293b")
LIGHT = colors.HexColor("#f1f5f9")


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("TitleBig", parent=ss["Title"], fontSize=24,
                          textColor=DARK, spaceAfter=6))
    ss.add(ParagraphStyle("Sub", parent=ss["Normal"], fontSize=11,
                          textColor=colors.HexColor("#64748b"), spaceAfter=18))
    ss.add(ParagraphStyle("H2", parent=ss["Heading2"], fontSize=15,
                          textColor=PRIMARY, spaceBefore=14, spaceAfter=8))
    ss.add(ParagraphStyle("Body", parent=ss["Normal"], fontSize=10,
                          leading=15, textColor=colors.HexColor("#334155")))
    return ss


def _fig_to_image(fig, width=16 * cm):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    buf.seek(0)
    ratio = fig.get_figheight() / fig.get_figwidth()
    return Image(buf, width=width, height=width * ratio)


def _info_table(info):
    rows = [
        ["Dataset", info.get("filename", "-")],
        ["Format", info.get("filetype", "-")],
        ["Rows", f"{info.get('rows', 0):,}"],
        ["Columns", info.get("columns", 0)],
        ["Numeric Columns", info.get("numeric_cols", 0)],
        ["Categorical Columns", info.get("categorical_cols", 0)],
        ["Missing Values", f"{info.get('missing', 0):,}"],
        ["Duplicate Rows", info.get("duplicates", 0)],
        ["Datetime Column", "Yes" if info.get("has_datetime") else "No"],
    ]
    t = Table(rows, colWidths=[6 * cm, 10 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT),
        ("TEXTCOLOR", (0, 0), (0, -1), DARK),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _stats_table(num_stats):
    header = ["Column", "Mean", "Median", "Std", "Min", "Max", "Outliers"]
    rows = [header]
    for s in num_stats[:18]:
        rows.append([s["column"], s["mean"], s["median"], s["std"],
                     s["min"], s["max"], s["outlier_count"]])
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _build_charts(df):
    """Return a list of reportlab Images built from the REAL dataframe.
    Covers histogram, boxplot, correlation heatmap, annotated correlation
    matrix, pie chart, scatter plot and a categorical bar chart."""
    images = []
    num = df.select_dtypes(include=["number"])
    cat = df.select_dtypes(exclude=["number", "datetime"])
    n_rows = max(1, len(df))

    # 1. Histogram — distribution of the first numeric column
    if num.shape[1] >= 1:
        col = num.columns[0]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.hist(num[col].dropna(), bins=30, color="#3b82f6", edgecolor="white")
        ax.set_title(f"Histogram — Distribution of {col}", fontsize=11)
        ax.set_xlabel(col); ax.set_ylabel("Frequency")
        ax.grid(alpha=0.2)
        images.append(("Histogram", _fig_to_image(fig)))

    # 2. Boxplot — up to the first 6 numeric columns (spot outliers at a glance)
    if num.shape[1] >= 1:
        cols = num.columns.tolist()[:6]
        data = [num[c].dropna().values for c in cols]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        bp = ax.boxplot(data, labels=cols, patch_artist=True, showfliers=True)
        palette = ["#3b82f6", "#8b5cf6", "#06b6d4", "#22c55e", "#f59e0b", "#ef4444"]
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color); patch.set_alpha(0.6)
        ax.set_title("Boxplot — Numeric Columns (Outlier View)", fontsize=11)
        ax.tick_params(axis="x", rotation=35, labelsize=7)
        ax.grid(alpha=0.2, axis="y")
        images.append(("Boxplot", _fig_to_image(fig)))

    # 3. Correlation Heatmap (colour map)
    if num.shape[1] >= 2:
        corr = num.corr()
        fig, ax = plt.subplots(figsize=(7, 5.5))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
        ax.set_yticklabels(corr.columns, fontsize=6)
        ax.set_title("Correlation Heatmap", fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        images.append(("Correlation Heatmap", _fig_to_image(fig)))

    # 4. Correlation Matrix (annotated values) — up to 8 columns to stay legible
    if num.shape[1] >= 2:
        sub = num.iloc[:, :8]
        corr = sub.corr().round(2)
        fig, ax = plt.subplots(figsize=(7, 5.2))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
        ax.set_yticklabels(corr.columns, fontsize=6)
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.5, color="#111")
        ax.set_title("Correlation Matrix (Annotated)", fontsize=11)
        images.append(("Correlation Matrix", _fig_to_image(fig)))

    # 5. Pie Chart — composition of the most meaningful categorical column
    pie_col = None
    for c in cat.columns:
        nun = df[c].nunique(dropna=True)
        if 2 <= nun <= 12 and (nun / n_rows) < 0.5:
            pie_col = c
            break
    if pie_col is not None:
        vc = df[pie_col].astype(str).value_counts().head(8)
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        palette = ["#3b82f6", "#8b5cf6", "#06b6d4", "#22c55e", "#f59e0b",
                   "#ef4444", "#ec4899", "#14b8a6"]
        ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%", startangle=90,
               colors=palette[:len(vc)], textprops={"fontsize": 7})
        ax.set_title(f"Pie Chart — {pie_col}", fontsize=11)
        images.append(("Pie Chart", _fig_to_image(fig)))

    # 6. Scatter Plot — first two numeric columns
    if num.shape[1] >= 2:
        x, y = num.columns[0], num.columns[1]
        sub = num[[x, y]].dropna()
        if len(sub) > 2000:
            sub = sub.sample(2000, random_state=42)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.scatter(sub[x], sub[y], s=12, alpha=0.5, color="#06b6d4")
        ax.set_title(f"Scatter Plot — {x} vs {y}", fontsize=11)
        ax.set_xlabel(x); ax.set_ylabel(y)
        ax.grid(alpha=0.2)
        images.append(("Scatter Plot", _fig_to_image(fig)))

    # 7. Top categories bar of the most meaningful categorical column
    col = None
    for c in cat.columns:
        nun = df[c].nunique(dropna=True)
        if 2 <= nun <= 30 and (nun / n_rows) < 0.5:
            col = c
            break
    if col is None and cat.shape[1] >= 1:
        col = min(cat.columns, key=lambda c: df[c].nunique(dropna=True))
    if col is not None:
        vc = df[col].astype(str).value_counts().head(10)
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.bar(vc.index, vc.values, color="#8b5cf6")
        ax.set_title(f"Top categories — {col}", fontsize=11)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.grid(alpha=0.2, axis="y")
        images.append(("Categories", _fig_to_image(fig)))

    return images


def generate_pdf(df, analysis, output_path, author="Auto EDA Insight"):
    """Create the PDF report at output_path. Returns the path."""
    info = analysis["dataset_info"]
    num_stats = analysis["numerical_stats"]
    cat_stats = analysis["categorical_stats"]
    insights = analysis["insights"]

    ss = _styles()
    doc = SimpleDocTemplate(output_path, pagesize=A4,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            leftMargin=2 * cm, rightMargin=2 * cm)
    flow = []

    # --- Cover ---
    flow.append(Paragraph("Auto EDA Insight Report", ss["TitleBig"]))
    flow.append(Paragraph(
        f"Automated Exploratory Data Analysis &mdash; {info.get('filename', '')}",
        ss["Sub"]))

    # --- 1. Dataset Information ---
    flow.append(Paragraph("1. Dataset Information", ss["H2"]))
    flow.append(_info_table(info))
    flow.append(Spacer(1, 0.4 * cm))

    # --- 2. Statistics ---
    flow.append(Paragraph("2. Statistics", ss["H2"]))
    if num_stats:
        flow.append(Paragraph("Numerical summary (top columns):", ss["Body"]))
        flow.append(Spacer(1, 0.2 * cm))
        flow.append(_stats_table(num_stats))
    else:
        flow.append(Paragraph("No numeric columns available.", ss["Body"]))
    flow.append(Spacer(1, 0.3 * cm))
    if cat_stats:
        lines = "<br/>".join(
            f"&bull; <b>{c['column']}</b>: {c['unique']} unique, mode = \"{c['mode']}\""
            for c in cat_stats[:8])
        flow.append(Paragraph("Categorical summary:", ss["Body"]))
        flow.append(Paragraph(lines, ss["Body"]))

    # --- 3. Visualizations ---
    flow.append(PageBreak())
    flow.append(Paragraph("3. Visualizations", ss["H2"]))
    charts = _build_charts(df)
    for idx, (caption, img) in enumerate(charts):
        flow.append(Paragraph(f"3.{idx + 1} {caption}", ss["Body"]))
        flow.append(Spacer(1, 0.15 * cm))
        flow.append(img)
        flow.append(Spacer(1, 0.5 * cm))
        # give large charts room to breathe across pages
        if idx in (1, 3, 5):
            flow.append(PageBreak())

    # --- 4. Insights ---
    flow.append(PageBreak())
    flow.append(Paragraph("4. Insights", ss["H2"]))
    for i in insights:
        flow.append(Paragraph(f"&bull; {i}", ss["Body"]))
        flow.append(Spacer(1, 0.1 * cm))

    # --- 5. Conclusion ---
    flow.append(Paragraph("5. Conclusion", ss["H2"]))
    quality = "good" if info["missing"] == 0 and info["duplicates"] == 0 else \
        "requires cleaning"
    conclusion = (
        f"The dataset <b>{info.get('filename','')}</b> comprises "
        f"{info['rows']:,} records across {info['columns']} variables "
        f"({info['numeric_cols']} numeric, {info['categorical_cols']} categorical). "
        f"Data quality is currently <b>{quality}</b> with {info['missing']:,} missing "
        f"cells and {info['duplicates']} duplicate rows. "
        "The automated analysis above summarises central tendency, dispersion, "
        "outliers and relationships between variables. Recommended next steps: "
        "address remaining missing values, review flagged outliers, and validate "
        "the strongest correlations before modelling."
    )
    flow.append(Paragraph(conclusion, ss["Body"]))
    flow.append(Spacer(1, 0.6 * cm))
    flow.append(Paragraph(
        f"<font size=8 color='#94a3b8'>Generated automatically by {author}.</font>",
        ss["Body"]))

    doc.build(flow)
    return output_path
