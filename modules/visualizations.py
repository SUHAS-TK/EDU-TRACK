"""Matplotlib visualizations styled for the EduTrack AI Dark Navy & Electric Blue theme."""

from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Dark Navy & Electric Blue SaaS Palette
BG_FIG = "#0B1220"
BG_AXES = "#111A2E"
TEXT_PRIMARY = "#E2E8F0"
TEXT_MUTED = "#94A3B8"
GRID_COLOR = "#1E293B"
BLUE_ELECTRIC = "#3B82F6"
CYAN_BRIGHT = "#38BDF8"
GREEN_GOOD = "#22C55E"
AMBER_WARN = "#F59E0B"
RED_CRIT = "#EF4444"
PURPLE_ACCENT = "#8B5CF6"


def _style_axis(ax: plt.Axes, fig: plt.Figure, title: str, xlabel: str = "", ylabel: str = "") -> None:
    fig.patch.set_facecolor(BG_FIG)
    ax.set_facecolor(BG_AXES)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12, fontweight="bold", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=10, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=10, labelpad=8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#263449")
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_attendance_vs_marks_scatter(
    student_df: pd.DataFrame,
    att_threshold: float = 75.0,
    marks_threshold: float = 40.0,
) -> plt.Figure:
    """Create Attendance vs Average Marks scatter plot colored by Academic Risk Level."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
    _style_axis(
        ax,
        fig,
        "Attendance vs. Average Marks (Risk Quadrant)",
        xlabel="Attendance Percentage (%)",
        ylabel="Average Marks (%)",
    )

    color_map = {
        "On Track": GREEN_GOOD,
        "Attendance Warning (65-75%)": AMBER_WARN,
        "Critical Attendance (<65%)": "#FB923C",
        "Low Marks Warning (<40%)": PURPLE_ACCENT,
        "High Risk (Low Attendance & Marks)": RED_CRIT,
    }

    if not student_df.empty:
        for level, color in color_map.items():
            subset = student_df[student_df["Academic_Risk_Level"] == level]
            if not subset.empty:
                ax.scatter(
                    subset["Attendance_Percentage"],
                    subset["Average_Marks"],
                    label=f"{level} ({len(subset)})",
                    color=color,
                    alpha=0.85,
                    edgecolors="#0B1220",
                    linewidth=0.6,
                    s=52,
                )

    ax.axvline(att_threshold, color=CYAN_BRIGHT, linestyle="--", linewidth=1.2, alpha=0.85, label=f"Attendance Threshold ({att_threshold:.0f}%)")
    ax.axhline(marks_threshold, color=RED_CRIT, linestyle=":", linewidth=1.2, alpha=0.85, label=f"Marks Warning ({marks_threshold:.0f}%)")

    ax.set_xlim(0, 104)
    ax.set_ylim(0, 104)
    leg = ax.legend(
        loc="lower right",
        fontsize=7.5,
        facecolor=BG_FIG,
        edgecolor="#263449",
        labelcolor=TEXT_PRIMARY,
        framealpha=0.9,
    )
    leg.set_title("Risk Categories", prop={"size": 8, "weight": "bold"})
    leg.get_title().set_color(TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def plot_subject_average_marks(subject_summary_df: pd.DataFrame) -> plt.Figure:
    """Create a subject-wise average marks bar chart."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
    _style_axis(
        ax,
        fig,
        "Subject-Wise Average Marks (%)",
        xlabel="Subject",
        ylabel="Average Marks (%)",
    )

    if not subject_summary_df.empty:
        subjects = subject_summary_df["Subject"].tolist()
        avgs = subject_summary_df["Avg_Marks_Pct"].tolist()
        palette = [BLUE_ELECTRIC, CYAN_BRIGHT, "#60A5FA", PURPLE_ACCENT, "#2DD4BF"]
        colors = [palette[i % len(palette)] for i in range(len(subjects))]

        bars = ax.bar(subjects, avgs, color=colors, width=0.55, edgecolor="#0B1220", linewidth=0.8)
        for bar, val in zip(bars, avgs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY,
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, 108)
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

    fig.tight_layout()
    return fig


def plot_attendance_distribution_pie(student_df: pd.DataFrame) -> plt.Figure:
    """Create an attendance distribution donut/pie chart."""
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=130)
    fig.patch.set_facecolor(BG_FIG)
    ax.set_facecolor(BG_AXES)
    ax.set_title("Attendance Status Distribution", color=TEXT_PRIMARY, fontsize=12, fontweight="bold", pad=12)

    if not student_df.empty:
        counts = student_df["Attendance_Status"].value_counts()
        order = ["Good", "Warning", "Critical"]
        labels: List[str] = []
        values: List[int] = []
        colors_map = {"Good": GREEN_GOOD, "Warning": AMBER_WARN, "Critical": RED_CRIT}
        colors: List[str] = []

        for status in order:
            c = int(counts.get(status, 0))
            if c > 0:
                labels.append(f"{status} ({c})")
                values.append(c)
                colors.append(colors_map[status])

        if values:
            wedges, texts, autotexts = ax.pie(
                values,
                labels=labels,
                colors=colors,
                autopct="%1.1f%%",
                startangle=140,
                pctdistance=0.76,
                wedgeprops={"width": 0.48, "edgecolor": BG_FIG, "linewidth": 2},
                textprops={"color": TEXT_PRIMARY, "fontsize": 9.5},
            )
            for at in autotexts:
                at.set_color("#0B1220")
                at.set_fontweight("bold")
            ax.legend(
                wedges,
                ["Good (>=75%)", "Warning (65-75%)", "Critical (<65%)"][: len(wedges)],
                loc="lower center",
                bbox_to_anchor=(0.5, -0.08),
                ncol=3,
                fontsize=8.5,
                facecolor=BG_FIG,
                edgecolor="#263449",
                labelcolor=TEXT_PRIMARY,
            )

    fig.tight_layout()
    return fig


def plot_top_10_performers(top_10_df: pd.DataFrame) -> plt.Figure:
    """Create a horizontal bar chart of the Top 10 students by Average Marks."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=130)
    _style_axis(
        ax,
        fig,
        "Top 10 Performers (Ranked via Selection Sort)",
        xlabel="Average Marks (%)",
        ylabel="Student",
    )

    if not top_10_df.empty:
        ordered = top_10_df.iloc[::-1].copy()
        labels = [f"#{r['Rank']} {r['Student_Name']} ({r['USN']})" for _, r in ordered.iterrows()]
        scores = ordered["Average_Marks"].tolist()

        bars = ax.barh(labels, scores, color=CYAN_BRIGHT, height=0.62, edgecolor="#0B1220")
        if bars:
            bars[-1].set_color(BLUE_ELECTRIC)

        for bar, score in zip(bars, scores):
            ax.text(
                bar.get_width() + 1.0,
                bar.get_y() + bar.get_height() / 2.0,
                f"{score:.1f}%",
                va="center",
                ha="left",
                color=TEXT_PRIMARY,
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_xlim(0, 112)

    fig.tight_layout()
    return fig


def plot_academic_risk_distribution(student_df: pd.DataFrame) -> plt.Figure:
    """Create a horizontal bar chart of Academic Risk Indicator distribution."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
    _style_axis(
        ax,
        fig,
        "Academic Risk Distribution (Rule-Based Monitoring)",
        xlabel="Number of Students",
        ylabel="Risk Category",
    )

    if not student_df.empty:
        order = [
            "On Track",
            "Attendance Warning (65-75%)",
            "Critical Attendance (<65%)",
            "Low Marks Warning (<40%)",
            "High Risk (Low Attendance & Marks)",
        ]
        color_map = {
            "On Track": GREEN_GOOD,
            "Attendance Warning (65-75%)": AMBER_WARN,
            "Critical Attendance (<65%)": "#FB923C",
            "Low Marks Warning (<40%)": PURPLE_ACCENT,
            "High Risk (Low Attendance & Marks)": RED_CRIT,
        }
        counts = student_df["Academic_Risk_Level"].value_counts()
        cats = [c for c in order if counts.get(c, 0) > 0]
        vals = [int(counts[c]) for c in cats]
        colors = [color_map[c] for c in cats]

        bars = ax.barh(cats, vals, color=colors, height=0.55, edgecolor="#0B1220")
        max_val = max(vals) if vals else 10
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_width() + max(0.4, max_val * 0.02),
                bar.get_y() + bar.get_height() / 2.0,
                str(val),
                va="center",
                color=TEXT_PRIMARY,
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_xlim(0, max_val * 1.18 + 1)

    fig.tight_layout()
    return fig


def plot_attendance_histogram(student_df: pd.DataFrame, threshold: float = 75.0) -> plt.Figure:
    """Create an attendance percentage distribution histogram."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
    _style_axis(
        ax,
        fig,
        "Attendance Percentage Distribution Histogram",
        xlabel="Attendance Percentage (%)",
        ylabel="Number of Students",
    )

    if not student_df.empty:
        att = student_df["Attendance_Percentage"].to_numpy(dtype=float)
        bins = np.arange(0, 106, 5)
        n, edges, patches = ax.hist(att, bins=bins, color=BLUE_ELECTRIC, edgecolor="#0B1220", alpha=0.88)

        for left_edge, patch in zip(edges[:-1], patches):
            if left_edge < 65:
                patch.set_facecolor(RED_CRIT)
            elif left_edge < threshold:
                patch.set_facecolor(AMBER_WARN)
            else:
                patch.set_facecolor(BLUE_ELECTRIC)

        mean_att = float(np.mean(att))
        ax.axvline(threshold, color=AMBER_WARN, linestyle="--", linewidth=1.4, label=f"Threshold ({threshold:.0f}%)")
        ax.axvline(mean_att, color=CYAN_BRIGHT, linestyle="-.", linewidth=1.4, label=f"Mean ({mean_att:.1f}%)")
        ax.legend(
            loc="upper left",
            fontsize=8.5,
            facecolor=BG_FIG,
            edgecolor="#263449",
            labelcolor=TEXT_PRIMARY,
        )

    fig.tight_layout()
    return fig
