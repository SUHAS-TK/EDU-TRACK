"""Rule-based academic monitoring analytics and KPI computation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

MONITORING_DISCLAIMER = (
    "Academic risk indicators are generated using configurable rule-based monitoring "
    "thresholds (Attendance < 65% Critical, 65% to < 75% Warning, >= 75% Good; "
    "Average Marks < 40% Performance Warning). These are educational monitoring rules, "
    "not scientifically validated AI predictions."
)


def apply_academic_risk_rules(
    student_df: pd.DataFrame,
    critical_att_threshold: float = 65.0,
    warning_att_threshold: float = 75.0,
    low_marks_threshold: float = 40.0,
) -> pd.DataFrame:
    """
    Evaluate rule-based attendance and academic performance indicators for each student.
    """
    if student_df.empty:
        return student_df.copy()

    df = student_df.copy()
    att = df["Attendance_Percentage"].to_numpy(dtype=float)
    marks = df["Average_Marks"].to_numpy(dtype=float)

    df["Attendance_Status"] = np.where(
        att < critical_att_threshold,
        "Critical",
        np.where(att < warning_att_threshold, "Warning", "Good"),
    )

    df["Performance_Status"] = np.where(
        marks < low_marks_threshold,
        "Performance Warning",
        "Satisfactory",
    )

    low_att = att < warning_att_threshold
    crit_att = att < critical_att_threshold
    low_marks = marks < low_marks_threshold

    df["Dual_Risk"] = low_att & low_marks
    df["Requires_Support"] = low_att | low_marks

    df["Academic_Risk_Level"] = np.select(
        [
            low_att & low_marks,
            crit_att & (~low_marks),
            (~crit_att) & low_att & (~low_marks),
            (~low_att) & low_marks,
        ],
        [
            "High Risk (Low Attendance & Marks)",
            "Critical Attendance (<65%)",
            "Attendance Warning (65-75%)",
            "Low Marks Warning (<40%)",
        ],
        default="On Track",
    )

    return df


def compute_kpis(
    analyzed_student_df: pd.DataFrame,
    warning_att_threshold: float = 75.0,
    low_marks_threshold: float = 40.0,
) -> Dict[str, Any]:
    """Compute summary dashboard KPIs using NumPy."""
    if analyzed_student_df.empty:
        return {
            "total_students": 0,
            "avg_attendance": 0.0,
            "avg_marks": 0.0,
            "below_att_threshold": 0,
            "critical_attendance": 0,
            "low_marks_count": 0,
            "dual_risk_count": 0,
            "support_needed_count": 0,
            "top_student": None,
        }

    att_arr = analyzed_student_df["Attendance_Percentage"].to_numpy(dtype=float)
    marks_arr = analyzed_student_df["Average_Marks"].to_numpy(dtype=float)

    top_idx = int(np.argmax(marks_arr))
    top_row = analyzed_student_df.iloc[top_idx]

    return {
        "total_students": int(len(analyzed_student_df)),
        "avg_attendance": float(np.round(np.mean(att_arr), 2)),
        "avg_marks": float(np.round(np.mean(marks_arr), 2)),
        "below_att_threshold": int(np.sum(att_arr < warning_att_threshold)),
        "critical_attendance": int((analyzed_student_df["Attendance_Status"] == "Critical").sum()),
        "low_marks_count": int(np.sum(marks_arr < low_marks_threshold)),
        "dual_risk_count": int(analyzed_student_df["Dual_Risk"].sum()),
        "support_needed_count": int(analyzed_student_df["Requires_Support"].sum()),
        "top_student": {
            "USN": str(top_row["USN"]),
            "Student_Name": str(top_row["Student_Name"]),
            "Average_Marks": float(top_row["Average_Marks"]),
            "Attendance_Percentage": float(top_row["Attendance_Percentage"]),
        },
    }


def compute_subject_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate subject-level attendance and marks performance metrics."""
    if subject_df.empty:
        return pd.DataFrame(
            columns=[
                "Subject",
                "Students",
                "Avg_Attendance_Pct",
                "Avg_Marks_Pct",
                "Min_Marks_Pct",
                "Max_Marks_Pct",
                "Pass_Rate_Pct",
            ]
        )

    df = subject_df.dropna(subset=["Subject"]).copy()
    grouped = (
        df.groupby("Subject", as_index=False)
        .agg(
            Students=("USN", "nunique"),
            Avg_Attendance_Pct=("Subject_Attendance_Pct", "mean"),
            Avg_Marks_Pct=("Subject_Marks_Pct", "mean"),
            Min_Marks_Pct=("Subject_Marks_Pct", "min"),
            Max_Marks_Pct=("Subject_Marks_Pct", "max"),
            Pass_Rate_Pct=("Subject_Marks_Pct", lambda s: float(np.mean(s.dropna() >= 40.0) * 100.0) if len(s.dropna()) else 0.0),
        )
    )
    for col in [
        "Avg_Attendance_Pct",
        "Avg_Marks_Pct",
        "Min_Marks_Pct",
        "Max_Marks_Pct",
        "Pass_Rate_Pct",
    ]:
        grouped[col] = np.round(grouped[col].fillna(0.0).to_numpy(dtype=float), 2)

    return grouped.sort_values("Avg_Marks_Pct", ascending=False).reset_index(drop=True)
