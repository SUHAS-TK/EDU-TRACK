"""Standard Python Linear Search implementation for finding students by USN."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


def linear_search_by_usn(
    records: List[Dict[str, Any]],
    target_usn: str,
    usn_key: str = "USN",
) -> Dict[str, Any]:
    """
    Sequentially search student records by USN using Linear Search (O(n)).

    Args:
        records: List of student profile dictionaries.
        target_usn: USN string to locate.
        usn_key: Dictionary key storing the student's USN.

    Returns:
        Dictionary with search outcome, matched index, comparison count,
        matched student record (if found), checked trace, and status message.
    """
    cleaned_target = str(target_usn or "").strip().upper()
    if not cleaned_target:
        return {
            "found": False,
            "index": -1,
            "comparisons": 0,
            "record": None,
            "trace": [],
            "message": "Please enter a valid USN to search.",
        }

    comparisons = 0
    trace: List[str] = []

    for idx in range(len(records)):
        record = records[idx]
        current_usn = str(record.get(usn_key, "")).strip().upper()
        comparisons += 1
        trace.append(current_usn)

        if current_usn == cleaned_target:
            return {
                "found": True,
                "index": idx,
                "comparisons": comparisons,
                "record": dict(record),
                "trace": trace,
                "message": (
                    f"Student '{cleaned_target}' found at index {idx} "
                    f"after {comparisons} linear comparison(s)."
                ),
            }

    return {
        "found": False,
        "index": -1,
        "comparisons": comparisons,
        "record": None,
        "trace": trace,
        "message": (
            f"No student found with USN '{cleaned_target}' after scanning "
            f"{comparisons} record(s)."
        ),
    }


def linear_search_dataframe(
    student_df: pd.DataFrame,
    target_usn: str,
    usn_col: str = "USN",
) -> Dict[str, Any]:
    """Convert a student summary DataFrame into records and run linear search by USN."""
    if student_df is None or student_df.empty:
        return {
            "found": False,
            "index": -1,
            "comparisons": 0,
            "record": None,
            "trace": [],
            "message": "No student records are currently loaded.",
        }
    records = student_df.to_dict(orient="records")
    return linear_search_by_usn(records, target_usn=target_usn, usn_key=usn_col)
