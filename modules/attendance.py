"""Attendance calculation, threshold filtering, and update utilities."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def calculate_attendance_percentage(classes_attended: float, total_classes: float) -> float:
    """
    Calculate attendance percentage using NumPy with division-by-zero protection
    and guaranteed [0.0, 100.0] bounds.
    """
    attended = float(classes_attended)
    total = float(total_classes)
    if total <= 0:
        return 0.0
    pct = np.divide(attended, total) * 100.0
    return float(np.round(np.clip(pct, 0.0, 100.0), 2))


def classify_attendance_status(
    attendance_pct: float,
    warning_threshold: float = 75.0,
    critical_threshold: float = 65.0,
) -> str:
    """Classify attendance status using configurable monitoring thresholds."""
    if attendance_pct < critical_threshold:
        return "Critical"
    if attendance_pct < warning_threshold:
        return "Warning"
    return "Good"


def apply_attendance_update(
    att_df: pd.DataFrame,
    usn: str,
    subject: str,
    classes_attended: int,
    total_classes: int,
    student_name: str | None = None,
    action_label: str = "Attendance Update",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply a validated attendance update to the attendance DataFrame and return
    both the updated DataFrame and a structured modification record for the Stack.
    """
    clean_usn = str(usn).strip().upper()
    clean_subject = str(subject).strip()

    if not clean_usn or not clean_subject:
        raise ValueError("Both USN and Subject are required for an attendance update.")
    if total_classes <= 0:
        raise ValueError("Total_Classes must be greater than 0.")
    if classes_attended < 0 or classes_attended > total_classes:
        raise ValueError("Classes_Attended must be between 0 and Total_Classes.")

    updated_df = att_df.copy()
    mask = (updated_df["USN"].str.upper() == clean_usn) & (
        updated_df["Subject"].str.lower() == clean_subject.lower()
    )

    new_pct = calculate_attendance_percentage(classes_attended, total_classes)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if mask.any():
        idx = updated_df.index[mask][0]
        resolved_name = str(updated_df.at[idx, "Student_Name"])
        previous_attended = int(updated_df.at[idx, "Classes_Attended"])
        previous_total = int(updated_df.at[idx, "Total_Classes"])
        previous_pct = float(updated_df.at[idx, "Subject_Attendance_Pct"])

        updated_df.at[idx, "Classes_Attended"] = int(classes_attended)
        updated_df.at[idx, "Total_Classes"] = int(total_classes)
        updated_df.at[idx, "Subject_Attendance_Pct"] = new_pct
        updated_df.at[idx, "Imputed_Attendance"] = False
    else:
        # Check if student exists in another subject to reuse name
        existing_student = updated_df.loc[updated_df["USN"].str.upper() == clean_usn, "Student_Name"]
        resolved_name = (
            str(existing_student.iloc[0])
            if not existing_student.empty
            else (str(student_name).strip() if student_name else f"Student {clean_usn}")
        )
        previous_attended = 0
        previous_total = 0
        previous_pct = 0.0

        new_row = pd.DataFrame(
            [
                {
                    "USN": clean_usn,
                    "Student_Name": resolved_name,
                    "Subject": clean_subject,
                    "Classes_Attended": int(classes_attended),
                    "Total_Classes": int(total_classes),
                    "Subject_Attendance_Pct": new_pct,
                    "Imputed_Attendance": False,
                }
            ]
        )
        updated_df = pd.concat([updated_df, new_row], ignore_index=True)

    event_record: Dict[str, Any] = {
        "USN": clean_usn,
        "Student_Name": resolved_name,
        "Subject": clean_subject,
        "Previous_Attended": previous_attended,
        "Previous_Total": previous_total,
        "Previous_Pct": previous_pct,
        "Classes_Attended": int(classes_attended),
        "Total_Classes": int(total_classes),
        "New_Pct": new_pct,
        "action": action_label,
        "timestamp": timestamp,
    }
    return updated_df, event_record


def get_defaulters(student_df: pd.DataFrame, threshold: float = 75.0) -> pd.DataFrame:
    """Return students whose overall attendance is strictly below `threshold`."""
    if student_df.empty:
        return student_df.copy()
    defaulters = student_df[student_df["Attendance_Percentage"] < threshold].copy()
    return defaulters.sort_values("Attendance_Percentage", ascending=True).reset_index(drop=True)
