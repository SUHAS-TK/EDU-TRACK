"""Data ingestion, validation, missing-value imputation, and Pandas merging utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd

ATTENDANCE_REQUIRED_COLUMNS = [
    "USN",
    "Student_Name",
    "Subject",
    "Classes_Attended",
    "Total_Classes",
]

MARKS_REQUIRED_COLUMNS = [
    "USN",
    "Student_Name",
    "Subject",
    "Marks_Obtained",
    "Maximum_Marks",
]

MISSING_ATTENDANCE_METHOD = (
    "Missing `Classes_Attended` values (where `Total_Classes > 0`) are imputed using the "
    "subject-level median attendance rate (falling back to the dataset mean attendance rate, "
    "or 75% if no valid records exist), rounded to the nearest integer and clipped to [0, Total_Classes]."
)

MISSING_MARKS_METHOD = (
    "Missing `Marks_Obtained` values (where `Maximum_Marks > 0`) are imputed using the "
    "subject-level median score percentage (falling back to the dataset mean score percentage), "
    "rounded to 2 decimal places and clipped to [0, Maximum_Marks]."
)


def load_tabular_file(source: Union[str, Path, Any], filename: str | None = None) -> pd.DataFrame:
    """
    Load a CSV or Excel (.xlsx/.xls) dataset into a Pandas DataFrame.

    Raises:
        ValueError: If file format is unsupported, empty, or unreadable.
    """
    if source is None:
        raise ValueError("No file provided.")

    inferred_name = filename
    if inferred_name is None:
        if isinstance(source, (str, Path)):
            inferred_name = str(source)
        elif hasattr(source, "name"):
            inferred_name = str(source.name)
        else:
            inferred_name = ""

    ext = Path(inferred_name).suffix.lower()

    try:
        if hasattr(source, "seek"):
            source.seek(0)

        if ext in {".xlsx", ".xls"}:
            df = pd.read_excel(source)
        elif ext == ".csv" or ext == "":
            df = pd.read_csv(source)
        else:
            raise ValueError(
                f"Unsupported file format '{ext}'. Please upload a .csv, .xlsx, or .xls file."
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read file '{inferred_name or 'upload'}': {exc}") from exc

    if df.empty:
        raise ValueError(f"The uploaded file '{inferred_name or 'dataset'}' contains no rows.")

    # Normalize column headers by trimming whitespace
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _check_required_columns(df: pd.DataFrame, required: List[str], label: str) -> List[str]:
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        return [
            f"{label} dataset is missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(required)}."
        ]
    return []


def _clean_text_series(series: pd.Series, upper: bool = False) -> pd.Series:
    cleaned = series.fillna("").astype(str).str.strip()
    cleaned = cleaned.replace({"nan": "", "None": "", "NULL": "", "null": ""})
    if upper:
        cleaned = cleaned.str.upper()
    return cleaned


def validate_and_clean_attendance(raw_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate, detect duplicates/invalid rows, and impute missing attendance records.

    Returns:
        Dictionary with clean_df, invalid_df, duplicate_df, errors, warnings, and stats.
    """
    errors = _check_required_columns(raw_df, ATTENDANCE_REQUIRED_COLUMNS, "Attendance")
    if errors:
        return {
            "is_valid": False,
            "clean_df": pd.DataFrame(columns=ATTENDANCE_REQUIRED_COLUMNS),
            "invalid_df": pd.DataFrame(),
            "duplicate_df": pd.DataFrame(),
            "errors": errors,
            "warnings": [],
            "stats": {
                "raw_rows": len(raw_df),
                "valid_rows": 0,
                "invalid_rows": len(raw_df),
                "duplicate_rows": 0,
                "imputed_rows": 0,
                "name_conflicts": 0,
            },
        }

    df = raw_df[ATTENDANCE_REQUIRED_COLUMNS].copy()
    df["USN"] = _clean_text_series(df["USN"], upper=True)
    df["Student_Name"] = _clean_text_series(df["Student_Name"])
    df["Subject"] = _clean_text_series(df["Subject"])
    df["Classes_Attended_Num"] = pd.to_numeric(df["Classes_Attended"], errors="coerce")
    df["Total_Classes_Num"] = pd.to_numeric(df["Total_Classes"], errors="coerce")

    warnings: List[str] = []
    invalid_reasons: List[Tuple[int, str]] = []

    for idx, row in df.iterrows():
        reasons: List[str] = []
        if not row["USN"]:
            reasons.append("Missing USN")
        if not row["Student_Name"]:
            reasons.append("Missing Student_Name")
        if not row["Subject"]:
            reasons.append("Missing Subject")

        total_cls = row["Total_Classes_Num"]
        attended = row["Classes_Attended_Num"]
        raw_att = row["Classes_Attended"]

        if pd.isna(total_cls) or total_cls <= 0:
            reasons.append("Total_Classes must be a positive number (> 0)")

        # Distinguish genuine missing attendance (NaN/blank) from non-numeric garbage
        is_blank_att = pd.isna(raw_att) or str(raw_att).strip() == ""
        if not is_blank_att and pd.isna(attended):
            reasons.append("Classes_Attended is non-numeric")
        elif not pd.isna(attended):
            if attended < 0:
                reasons.append("Classes_Attended cannot be negative")
            if not pd.isna(total_cls) and total_cls > 0 and attended > total_cls:
                reasons.append("Classes_Attended exceeds Total_Classes")

        if reasons:
            invalid_reasons.append((idx, "; ".join(reasons)))

    invalid_indices = [idx for idx, _ in invalid_reasons]
    invalid_df = raw_df.loc[invalid_indices].copy() if invalid_indices else pd.DataFrame()
    if not invalid_df.empty:
        invalid_df["Validation_Error"] = [reason for _, reason in invalid_reasons]
        warnings.append(
            f"Excluded {len(invalid_df)} invalid attendance record(s) (e.g., invalid sessions, "
            f"negative values, or attended > total)."
        )

    valid_df = df.drop(index=invalid_indices).copy()
    if valid_df.empty:
        return {
            "is_valid": False,
            "clean_df": pd.DataFrame(columns=ATTENDANCE_REQUIRED_COLUMNS),
            "invalid_df": invalid_df,
            "duplicate_df": pd.DataFrame(),
            "errors": ["No valid attendance records remain after validation."],
            "warnings": warnings,
            "stats": {
                "raw_rows": len(raw_df),
                "valid_rows": 0,
                "invalid_rows": len(invalid_df),
                "duplicate_rows": 0,
                "imputed_rows": 0,
                "name_conflicts": 0,
            },
        }

    # Detect duplicate (USN, Subject) records
    dup_mask = valid_df.duplicated(subset=["USN", "Subject"], keep="first")
    duplicate_df = valid_df.loc[dup_mask, ATTENDANCE_REQUIRED_COLUMNS].copy()
    if not duplicate_df.empty:
        warnings.append(
            f"Detected and removed {len(duplicate_df)} duplicate (USN, Subject) attendance record(s); "
            "kept the first occurrence."
        )
        valid_df = valid_df.loc[~dup_mask].copy()

    # Check if any USN maps to multiple conflicting student names
    name_counts = valid_df.groupby("USN")["Student_Name"].nunique()
    conflicting_usns = name_counts[name_counts > 1].index.tolist()
    if conflicting_usns:
        warnings.append(
            f"Found inconsistent Student_Name values for {len(conflicting_usns)} USN(s): "
            f"{', '.join(conflicting_usns[:5])}. Standardized using first name occurrence."
        )
        first_names = valid_df.groupby("USN")["Student_Name"].first().to_dict()
        valid_df["Student_Name"] = valid_df["USN"].map(first_names)

    # Impute missing Classes_Attended using documented subject-median attendance rate
    missing_mask = valid_df["Classes_Attended_Num"].isna()
    imputed_count = int(missing_mask.sum())
    valid_df["Imputed_Attendance"] = False

    if imputed_count > 0:
        non_missing = valid_df.loc[~missing_mask].copy()
        if not non_missing.empty:
            non_missing["_rate"] = non_missing["Classes_Attended_Num"] / non_missing["Total_Classes_Num"]
            subject_medians = non_missing.groupby("Subject")["_rate"].median().to_dict()
            overall_mean = float(non_missing["_rate"].mean())
        else:
            subject_medians = {}
            overall_mean = 0.75

        for idx in valid_df.index[missing_mask]:
            sub = valid_df.at[idx, "Subject"]
            total_cls = float(valid_df.at[idx, "Total_Classes_Num"])
            rate = float(subject_medians.get(sub, overall_mean))
            imputed_val = int(np.clip(np.round(rate * total_cls), 0, total_cls))
            valid_df.at[idx, "Classes_Attended_Num"] = imputed_val
            valid_df.at[idx, "Imputed_Attendance"] = True

        warnings.append(
            f"Imputed {imputed_count} missing `Classes_Attended` value(s) using subject-median attendance rate."
        )

    valid_df["Classes_Attended"] = valid_df["Classes_Attended_Num"].round().astype(int)
    valid_df["Total_Classes"] = valid_df["Total_Classes_Num"].round().astype(int)

    # Guarantee 0 <= Attendance_Percentage <= 100 using NumPy
    attended_arr = valid_df["Classes_Attended"].to_numpy(dtype=float)
    total_arr = valid_df["Total_Classes"].to_numpy(dtype=float)
    pct_arr = np.where(total_arr > 0, (attended_arr / total_arr) * 100.0, 0.0)
    valid_df["Subject_Attendance_Pct"] = np.round(np.clip(pct_arr, 0.0, 100.0), 2)

    clean_cols = ATTENDANCE_REQUIRED_COLUMNS + ["Subject_Attendance_Pct", "Imputed_Attendance"]
    clean_df = valid_df[clean_cols].reset_index(drop=True)

    return {
        "is_valid": True,
        "clean_df": clean_df,
        "invalid_df": invalid_df.reset_index(drop=True),
        "duplicate_df": duplicate_df.reset_index(drop=True),
        "errors": [],
        "warnings": warnings,
        "stats": {
            "raw_rows": len(raw_df),
            "valid_rows": len(clean_df),
            "invalid_rows": len(invalid_df),
            "duplicate_rows": len(duplicate_df),
            "imputed_rows": imputed_count,
            "name_conflicts": len(conflicting_usns),
        },
    }


def validate_and_clean_marks(raw_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate, detect duplicates/invalid rows, and clean examination marks records.
    """
    errors = _check_required_columns(raw_df, MARKS_REQUIRED_COLUMNS, "Examination Marks")
    if errors:
        return {
            "is_valid": False,
            "clean_df": pd.DataFrame(columns=MARKS_REQUIRED_COLUMNS),
            "invalid_df": pd.DataFrame(),
            "duplicate_df": pd.DataFrame(),
            "errors": errors,
            "warnings": [],
            "stats": {
                "raw_rows": len(raw_df),
                "valid_rows": 0,
                "invalid_rows": len(raw_df),
                "duplicate_rows": 0,
                "imputed_rows": 0,
                "name_conflicts": 0,
            },
        }

    df = raw_df[MARKS_REQUIRED_COLUMNS].copy()
    df["USN"] = _clean_text_series(df["USN"], upper=True)
    df["Student_Name"] = _clean_text_series(df["Student_Name"])
    df["Subject"] = _clean_text_series(df["Subject"])
    df["Marks_Num"] = pd.to_numeric(df["Marks_Obtained"], errors="coerce")
    df["Max_Num"] = pd.to_numeric(df["Maximum_Marks"], errors="coerce")

    warnings: List[str] = []
    invalid_reasons: List[Tuple[int, str]] = []

    for idx, row in df.iterrows():
        reasons: List[str] = []
        if not row["USN"]:
            reasons.append("Missing USN")
        if not row["Student_Name"]:
            reasons.append("Missing Student_Name")
        if not row["Subject"]:
            reasons.append("Missing Subject")

        max_m = row["Max_Num"]
        marks = row["Marks_Num"]
        raw_m = row["Marks_Obtained"]

        if pd.isna(max_m) or max_m <= 0:
            reasons.append("Maximum_Marks must be positive (> 0)")

        is_blank_marks = pd.isna(raw_m) or str(raw_m).strip() == ""
        if not is_blank_marks and pd.isna(marks):
            reasons.append("Marks_Obtained is non-numeric")
        elif not pd.isna(marks):
            if marks < 0:
                reasons.append("Marks_Obtained cannot be negative")
            if not pd.isna(max_m) and max_m > 0 and marks > max_m:
                reasons.append("Marks_Obtained exceeds Maximum_Marks")

        if reasons:
            invalid_reasons.append((idx, "; ".join(reasons)))

    invalid_indices = [idx for idx, _ in invalid_reasons]
    invalid_df = raw_df.loc[invalid_indices].copy() if invalid_indices else pd.DataFrame()
    if not invalid_df.empty:
        invalid_df["Validation_Error"] = [reason for _, reason in invalid_reasons]
        warnings.append(
            f"Excluded {len(invalid_df)} invalid marks record(s) (e.g., marks > maximum marks, "
            "negative marks, or invalid Maximum_Marks)."
        )

    valid_df = df.drop(index=invalid_indices).copy()
    if valid_df.empty:
        return {
            "is_valid": False,
            "clean_df": pd.DataFrame(columns=MARKS_REQUIRED_COLUMNS),
            "invalid_df": invalid_df,
            "duplicate_df": pd.DataFrame(),
            "errors": ["No valid marks records remain after validation."],
            "warnings": warnings,
            "stats": {
                "raw_rows": len(raw_df),
                "valid_rows": 0,
                "invalid_rows": len(invalid_df),
                "duplicate_rows": 0,
                "imputed_rows": 0,
                "name_conflicts": 0,
            },
        }

    dup_mask = valid_df.duplicated(subset=["USN", "Subject"], keep="first")
    duplicate_df = valid_df.loc[dup_mask, MARKS_REQUIRED_COLUMNS].copy()
    if not duplicate_df.empty:
        warnings.append(
            f"Detected and removed {len(duplicate_df)} duplicate (USN, Subject) marks record(s); "
            "kept the first occurrence."
        )
        valid_df = valid_df.loc[~dup_mask].copy()

    name_counts = valid_df.groupby("USN")["Student_Name"].nunique()
    conflicting_usns = name_counts[name_counts > 1].index.tolist()
    if conflicting_usns:
        warnings.append(
            f"Found inconsistent Student_Name values in marks for {len(conflicting_usns)} USN(s). "
            "Standardized using first occurrence."
        )
        first_names = valid_df.groupby("USN")["Student_Name"].first().to_dict()
        valid_df["Student_Name"] = valid_df["USN"].map(first_names)

    missing_mask = valid_df["Marks_Num"].isna()
    imputed_count = int(missing_mask.sum())
    valid_df["Imputed_Marks"] = False

    if imputed_count > 0:
        non_missing = valid_df.loc[~missing_mask].copy()
        if not non_missing.empty:
            non_missing["_pct"] = non_missing["Marks_Num"] / non_missing["Max_Num"]
            subject_medians = non_missing.groupby("Subject")["_pct"].median().to_dict()
            overall_mean = float(non_missing["_pct"].mean())
        else:
            subject_medians = {}
            overall_mean = 0.50

        for idx in valid_df.index[missing_mask]:
            sub = valid_df.at[idx, "Subject"]
            max_m = float(valid_df.at[idx, "Max_Num"])
            rate = float(subject_medians.get(sub, overall_mean))
            valid_df.at[idx, "Marks_Num"] = round(float(np.clip(rate * max_m, 0.0, max_m)), 2)
            valid_df.at[idx, "Imputed_Marks"] = True

        warnings.append(
            f"Imputed {imputed_count} missing `Marks_Obtained` value(s) using subject-median percentage."
        )

    valid_df["Marks_Obtained"] = np.round(valid_df["Marks_Num"].to_numpy(dtype=float), 2)
    valid_df["Maximum_Marks"] = np.round(valid_df["Max_Num"].to_numpy(dtype=float), 2)

    marks_arr = valid_df["Marks_Obtained"].to_numpy(dtype=float)
    max_arr = valid_df["Maximum_Marks"].to_numpy(dtype=float)
    pct_arr = np.where(max_arr > 0, (marks_arr / max_arr) * 100.0, 0.0)
    valid_df["Subject_Marks_Pct"] = np.round(np.clip(pct_arr, 0.0, 100.0), 2)

    clean_cols = MARKS_REQUIRED_COLUMNS + ["Subject_Marks_Pct", "Imputed_Marks"]
    clean_df = valid_df[clean_cols].reset_index(drop=True)

    return {
        "is_valid": True,
        "clean_df": clean_df,
        "invalid_df": invalid_df.reset_index(drop=True),
        "duplicate_df": duplicate_df.reset_index(drop=True),
        "errors": [],
        "warnings": warnings,
        "stats": {
            "raw_rows": len(raw_df),
            "valid_rows": len(clean_df),
            "invalid_rows": len(invalid_df),
            "duplicate_rows": len(duplicate_df),
            "imputed_rows": imputed_count,
            "name_conflicts": len(conflicting_usns),
        },
    }


def merge_attendance_and_marks(
    att_df: pd.DataFrame,
    marks_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Merge cleaned attendance and examination marks datasets by USN using Pandas,
    and compute per-student NumPy aggregations safely.
    """
    if att_df.empty or marks_df.empty:
        return {
            "student_df": pd.DataFrame(),
            "subject_df": pd.DataFrame(),
            "unmatched_att_usns": [],
            "unmatched_marks_usns": [],
        }

    # 1. Student-level attendance aggregation by USN
    att_grouped = (
        att_df.groupby("USN", as_index=False)
        .agg(
            Student_Name_Att=("Student_Name", "first"),
            Subjects_Attended_Count=("Subject", "nunique"),
            Total_Classes_Attended=("Classes_Attended", "sum"),
            Total_Classes_Held=("Total_Classes", "sum"),
        )
    )
    att_num = att_grouped["Total_Classes_Attended"].to_numpy(dtype=float)
    tot_num = att_grouped["Total_Classes_Held"].to_numpy(dtype=float)
    att_pct = np.where(tot_num > 0, (att_num / tot_num) * 100.0, 0.0)
    att_grouped["Attendance_Percentage"] = np.round(np.clip(att_pct, 0.0, 100.0), 2)

    # 2. Student-level marks aggregation by USN
    marks_grouped = (
        marks_df.groupby("USN", as_index=False)
        .agg(
            Student_Name_Marks=("Student_Name", "first"),
            Subjects_Exam_Count=("Subject", "nunique"),
            Total_Marks_Obtained=("Marks_Obtained", "sum"),
            Total_Maximum_Marks=("Maximum_Marks", "sum"),
            Mean_Subject_Pct=("Subject_Marks_Pct", "mean"),
        )
    )
    m_obt = marks_grouped["Total_Marks_Obtained"].to_numpy(dtype=float)
    m_max = marks_grouped["Total_Maximum_Marks"].to_numpy(dtype=float)
    marks_pct = np.where(m_max > 0, (m_obt / m_max) * 100.0, 0.0)
    marks_grouped["Average_Marks"] = np.round(np.clip(marks_pct, 0.0, 100.0), 2)

    # 3. Merge student summaries on USN using Pandas
    student_df = pd.merge(att_grouped, marks_grouped, on="USN", how="outer")
    student_df["Student_Name"] = (
        student_df["Student_Name_Att"]
        .fillna(student_df["Student_Name_Marks"])
        .fillna("Unknown")
    )

    att_usns = set(att_grouped["USN"])
    marks_usns = set(marks_grouped["USN"])
    unmatched_att_usns = sorted(att_usns - marks_usns)
    unmatched_marks_usns = sorted(marks_usns - att_usns)

    numeric_fill_zero = [
        "Subjects_Attended_Count",
        "Total_Classes_Attended",
        "Total_Classes_Held",
        "Attendance_Percentage",
        "Subjects_Exam_Count",
        "Total_Marks_Obtained",
        "Total_Maximum_Marks",
        "Average_Marks",
    ]
    for col in numeric_fill_zero:
        student_df[col] = pd.to_numeric(student_df[col], errors="coerce").fillna(0.0)

    for int_col in [
        "Subjects_Attended_Count",
        "Total_Classes_Attended",
        "Total_Classes_Held",
        "Subjects_Exam_Count",
    ]:
        student_df[int_col] = student_df[int_col].astype(int)

    ordered_cols = [
        "USN",
        "Student_Name",
        "Subjects_Attended_Count",
        "Total_Classes_Attended",
        "Total_Classes_Held",
        "Attendance_Percentage",
        "Subjects_Exam_Count",
        "Total_Marks_Obtained",
        "Total_Maximum_Marks",
        "Average_Marks",
    ]
    student_df = student_df[ordered_cols].sort_values("USN").reset_index(drop=True)

    # 4. Subject-level merge on (USN, Subject)
    subject_df = pd.merge(
        att_df,
        marks_df,
        on=["USN", "Subject"],
        how="outer",
        suffixes=("_Att", "_Marks"),
    )
    subject_df["Student_Name"] = (
        subject_df["Student_Name_Att"]
        .fillna(subject_df["Student_Name_Marks"])
        .fillna("Unknown")
    )
    subject_df = subject_df.drop(
        columns=[c for c in ["Student_Name_Att", "Student_Name_Marks"] if c in subject_df.columns]
    )
    subject_df = subject_df.sort_values(["USN", "Subject"]).reset_index(drop=True)

    return {
        "student_df": student_df,
        "subject_df": subject_df,
        "unmatched_att_usns": unmatched_att_usns,
        "unmatched_marks_usns": unmatched_marks_usns,
    }
