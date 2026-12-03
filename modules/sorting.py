"""Standard Python Selection Sort implementation for ranking students by academic metrics."""

from __future__ import annotations

from typing import Any, Dict, List


def selection_sort_students(
    records: List[Dict[str, Any]],
    key: str = "Average_Marks",
    ascending: bool = False,
    capture_steps: bool = True,
    max_trace_steps: int = 25,
) -> Dict[str, Any]:
    """
    Sort student records using explicit Selection Sort (O(n^2) comparisons, O(n) swaps).

    Args:
        records: List of student dictionaries.
        key: Numeric field name to sort by (e.g. 'Average_Marks' or 'Attendance_Percentage').
        ascending: If True, sort lowest-to-highest; otherwise highest-to-lowest.
        capture_steps: Whether to record pass-by-pass Selection Sort steps for UI inspection.
        max_trace_steps: Maximum number of passes to capture in the trace log.

    Returns:
        Dictionary containing sorted_records, comparisons, swaps, passes, and steps.
    """
    arr = [dict(rec) for rec in records]
    n = len(arr)
    comparisons = 0
    swaps = 0
    steps: List[Dict[str, Any]] = []

    for i in range(n - 1):
        selected_idx = i
        selected_val = float(arr[selected_idx].get(key, 0.0))

        for j in range(i + 1, n):
            candidate_val = float(arr[j].get(key, 0.0))
            comparisons += 1
            if ascending:
                if candidate_val < selected_val:
                    selected_idx = j
                    selected_val = candidate_val
            else:
                if candidate_val > selected_val:
                    selected_idx = j
                    selected_val = candidate_val

        did_swap = selected_idx != i
        prev_usn = arr[i].get("USN", "")
        chosen_usn = arr[selected_idx].get("USN", "")
        chosen_name = arr[selected_idx].get("Student_Name", "")

        if did_swap:
            arr[i], arr[selected_idx] = arr[selected_idx], arr[i]
            swaps += 1

        if capture_steps and i < max_trace_steps:
            steps.append(
                {
                    "Pass": i + 1,
                    "Position_Index": i,
                    "Selected_USN": chosen_usn,
                    "Selected_Name": chosen_name,
                    "Metric_Value": round(selected_val, 2),
                    "Swapped_With": prev_usn if did_swap else "No Swap (Already Optimal)",
                    "Swapped": did_swap,
                }
            )

    # Assign 1-based Rank based on the resulting sort order
    for rank_idx in range(n):
        arr[rank_idx]["Rank"] = rank_idx + 1

    return {
        "sorted_records": arr,
        "comparisons": comparisons,
        "swaps": swaps,
        "passes": max(0, n - 1),
        "steps": steps,
    }


def get_top_performers(
    records: List[Dict[str, Any]],
    top_n: int = 10,
    key: str = "Average_Marks",
) -> List[Dict[str, Any]]:
    """Return top N performers ranked descending using Selection Sort."""
    if not records or top_n <= 0:
        return []
    result = selection_sort_students(
        records,
        key=key,
        ascending=False,
        capture_steps=False,
    )
    return result["sorted_records"][:top_n]
