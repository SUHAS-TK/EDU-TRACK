"""
EduTrack AI – Student Attendance Monitoring & Academic Performance Dashboard
Main Streamlit Application
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.analytics import (
    MONITORING_DISCLAIMER,
    apply_academic_risk_rules,
    compute_kpis,
    compute_subject_summary,
)
from modules.attendance import apply_attendance_update, get_defaulters
from modules.data_processing import (
    MISSING_ATTENDANCE_METHOD,
    MISSING_MARKS_METHOD,
    load_tabular_file,
    merge_attendance_and_marks,
    validate_and_clean_attendance,
    validate_and_clean_marks,
)
from modules.queue import AttendanceQueue
from modules.searching import linear_search_dataframe
from modules.sorting import get_top_performers, selection_sort_students
from modules.stack import AttendanceStack
from modules.visualizations import (
    plot_academic_risk_distribution,
    plot_attendance_distribution_pie,
    plot_attendance_histogram,
    plot_attendance_vs_marks_scatter,
    plot_subject_average_marks,
    plot_top_10_performers,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
REPORTS_DIR = BASE_DIR / "reports"
SAMPLE_ATT_PATH = DATA_DIR / "sample_attendance.csv"
SAMPLE_MARKS_PATH = DATA_DIR / "sample_marks.csv"

st.set_page_config(
    page_title="EduTrack AI – Academic Monitoring Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Load custom SaaS dark-navy CSS from assets/styles.css."""
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, delta: str = "", accent_class: str = "kpi-accent-blue") -> str:
    """Return HTML markup for a styled KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    return (
        f'<div class="kpi-card">'
        f'  <div class="kpi-label">{label}</div>'
        f'  <div class="kpi-value {accent_class}">{value}</div>'
        f'  {delta_html}'
        f'</div>'
    )


def status_pill(text: str, kind: str = "info") -> str:
    """Return HTML badge pill."""
    return f'<span class="status-pill pill-{kind}">{text}</span>'


def _seed_data_structures_from_dataset(att_df: pd.DataFrame) -> None:
    """Populate initial stack/queue entries derived directly from loaded dataset records."""
    stack = AttendanceStack(max_size=100)
    queue = AttendanceQueue()

    if not att_df.empty:
        # Log imputed records (or first 3 rows if none imputed) onto the Stack
        imputed = att_df[att_df["Imputed_Attendance"]] if "Imputed_Attendance" in att_df.columns else pd.DataFrame()
        seed_rows = imputed.head(4) if not imputed.empty else att_df.head(3)
        for _, row in seed_rows.iterrows():
            action = "Missing Value Imputed" if bool(row.get("Imputed_Attendance", False)) else "Initial Record Sync"
            stack.push(
                {
                    "USN": row["USN"],
                    "Student_Name": row["Student_Name"],
                    "Subject": row["Subject"],
                    "Classes_Attended": int(row["Classes_Attended"]),
                    "Total_Classes": int(row["Total_Classes"]),
                    "New_Pct": float(row["Subject_Attendance_Pct"]),
                    "action": action,
                }
            )

        # Queue 2 sample pending updates derived from actual students in the dataset
        for _, row in att_df.iloc[:2].iterrows():
            new_att = min(int(row["Total_Classes"]), int(row["Classes_Attended"]) + 1)
            queue.enqueue(
                {
                    "USN": row["USN"],
                    "Student_Name": row["Student_Name"],
                    "Subject": row["Subject"],
                    "Classes_Attended": new_att,
                    "Total_Classes": int(row["Total_Classes"]),
                }
            )

    st.session_state["att_stack"] = stack
    st.session_state["att_queue"] = queue


def _load_datasets_into_state(
    raw_att: pd.DataFrame,
    raw_marks: pd.DataFrame,
    source_label: str,
) -> Tuple[bool, list[str]]:
    """Validate, clean, merge, and store datasets in Streamlit session_state."""
    att_res = validate_and_clean_attendance(raw_att)
    marks_res = validate_and_clean_marks(raw_marks)

    errors = att_res["errors"] + marks_res["errors"]
    if errors:
        return False, errors

    merged = merge_attendance_and_marks(att_res["clean_df"], marks_res["clean_df"])

    st.session_state["raw_att_df"] = raw_att
    st.session_state["raw_marks_df"] = raw_marks
    st.session_state["clean_att_df"] = att_res["clean_df"]
    st.session_state["clean_marks_df"] = marks_res["clean_df"]
    st.session_state["att_validation"] = att_res
    st.session_state["marks_validation"] = marks_res
    st.session_state["student_df"] = merged["student_df"]
    st.session_state["subject_df"] = merged["subject_df"]
    st.session_state["merge_info"] = {
        "unmatched_att_usns": merged["unmatched_att_usns"],
        "unmatched_marks_usns": merged["unmatched_marks_usns"],
    }
    st.session_state["data_source_label"] = source_label
    _seed_data_structures_from_dataset(att_res["clean_df"])
    return True, []


def initialize_session_state() -> None:
    """Initialize session state with the 120-student sample dataset on first run."""
    if "initialized" in st.session_state:
        return

    if not SAMPLE_ATT_PATH.exists() or not SAMPLE_MARKS_PATH.exists():
        st.error(
            f"Sample datasets were not found in `{DATA_DIR}`. "
            "Please upload attendance and examination marks files from the sidebar."
        )
        st.session_state["initialized"] = True
        st.session_state["clean_att_df"] = pd.DataFrame()
        st.session_state["clean_marks_df"] = pd.DataFrame()
        st.session_state["student_df"] = pd.DataFrame()
        st.session_state["subject_df"] = pd.DataFrame()
        st.session_state["att_stack"] = AttendanceStack()
        st.session_state["att_queue"] = AttendanceQueue()
        return

    raw_att = load_tabular_file(SAMPLE_ATT_PATH)
    raw_marks = load_tabular_file(SAMPLE_MARKS_PATH)
    _load_datasets_into_state(raw_att, raw_marks, "Sample Dataset (120 Students)")
    st.session_state["initialized"] = True


def refresh_merged_state() -> None:
    """Recompute student & subject merged DataFrames after an attendance mutation."""
    clean_att = st.session_state["clean_att_df"]
    clean_marks = st.session_state["clean_marks_df"]
    merged = merge_attendance_and_marks(clean_att, clean_marks)
    st.session_state["student_df"] = merged["student_df"]
    st.session_state["subject_df"] = merged["subject_df"]
    st.session_state["merge_info"] = {
        "unmatched_att_usns": merged["unmatched_att_usns"],
        "unmatched_marks_usns": merged["unmatched_marks_usns"],
    }


def render_dataset_upload_panel(key_prefix: str = "sidebar") -> None:
    """Reusable uploader + sample dataset download controls."""
    att_file = st.file_uploader(
        "Upload Attendance (CSV / Excel)",
        type=["csv", "xlsx", "xls"],
        key=f"{key_prefix}_att_uploader",
        help="Required: USN, Student_Name, Subject, Classes_Attended, Total_Classes",
    )
    marks_file = st.file_uploader(
        "Upload Examination Marks (CSV / Excel)",
        type=["csv", "xlsx", "xls"],
        key=f"{key_prefix}_marks_uploader",
        help="Required: USN, Student_Name, Subject, Marks_Obtained, Maximum_Marks",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Apply Uploaded Files", key=f"{key_prefix}_apply_btn", type="primary", width="stretch"):
            if att_file is None and marks_file is None:
                st.warning("Upload at least one file (Attendance or Marks) first.")
            else:
                try:
                    raw_att = (
                        load_tabular_file(att_file)
                        if att_file is not None
                        else st.session_state.get("raw_att_df", pd.DataFrame())
                    )
                    raw_marks = (
                        load_tabular_file(marks_file)
                        if marks_file is not None
                        else st.session_state.get("raw_marks_df", pd.DataFrame())
                    )
                    ok, errs = _load_datasets_into_state(raw_att, raw_marks, "Uploaded Custom Dataset")
                    if ok:
                        st.success("Uploaded dataset(s) validated, cleaned, and merged!")
                        st.rerun()
                    else:
                        for err in errs:
                            st.error(err)
                except ValueError as exc:
                    st.error(str(exc))

    with col2:
        if st.button("Load Sample Data", key=f"{key_prefix}_reset_btn", width="stretch"):
            if SAMPLE_ATT_PATH.exists() and SAMPLE_MARKS_PATH.exists():
                raw_att = load_tabular_file(SAMPLE_ATT_PATH)
                raw_marks = load_tabular_file(SAMPLE_MARKS_PATH)
                _load_datasets_into_state(raw_att, raw_marks, "Sample Dataset (120 Students)")
                st.success("Restored 120-student sample datasets.")
                st.rerun()
            else:
                st.error("Sample CSV files not found in `data/`.")

    if SAMPLE_ATT_PATH.exists() and SAMPLE_MARKS_PATH.exists():
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.download_button(
                "Sample Attendance CSV",
                data=SAMPLE_ATT_PATH.read_bytes(),
                file_name="sample_attendance.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_sample_att",
                width="stretch",
            )
        with d_col2:
            st.download_button(
                "Sample Marks CSV",
                data=SAMPLE_MARKS_PATH.read_bytes(),
                file_name="sample_marks.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_sample_marks",
                width="stretch",
            )


def render_validation_diagnostics() -> None:
    """Display dataset previews, validation summaries, and documented missing-value methods."""
    att_val = st.session_state.get("att_validation", {})
    marks_val = st.session_state.get("marks_validation", {})
    merge_info = st.session_state.get("merge_info", {})

    if not att_val or not marks_val:
        return

    with st.expander("Data Quality, Validation Report & Dataset Previews", expanded=False):
        st.info(f"**Missing Attendance Handling:** {MISSING_ATTENDANCE_METHOD}")
        st.caption(f"**Missing Marks Handling:** {MISSING_MARKS_METHOD}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Attendance Dataset Diagnostics")
            stats = att_val.get("stats", {})
            st.write(
                f"- Raw rows: **{stats.get('raw_rows', 0)}** | Valid rows: **{stats.get('valid_rows', 0)}**\n"
                f"- Imputed missing cells: **{stats.get('imputed_rows', 0)}** | "
                f"Duplicates removed: **{stats.get('duplicate_rows', 0)}** | "
                f"Invalid excluded: **{stats.get('invalid_rows', 0)}**"
            )
            for w in att_val.get("warnings", []):
                st.warning(w)
            st.markdown("**Preview (Cleaned Attendance)**")
            st.dataframe(st.session_state["clean_att_df"].head(12), width="stretch", height=240)
            if not att_val.get("invalid_df", pd.DataFrame()).empty:
                st.markdown("**Flagged Invalid Attendance Rows**")
                st.dataframe(att_val["invalid_df"], width="stretch", height=160)
            if not att_val.get("duplicate_df", pd.DataFrame()).empty:
                st.markdown("**Removed Duplicate (USN, Subject) Attendance Rows**")
                st.dataframe(att_val["duplicate_df"], width="stretch", height=160)

        with c2:
            st.markdown("#### Examination Marks Diagnostics")
            stats = marks_val.get("stats", {})
            st.write(
                f"- Raw rows: **{stats.get('raw_rows', 0)}** | Valid rows: **{stats.get('valid_rows', 0)}**\n"
                f"- Imputed missing cells: **{stats.get('imputed_rows', 0)}** | "
                f"Duplicates removed: **{stats.get('duplicate_rows', 0)}** | "
                f"Invalid excluded: **{stats.get('invalid_rows', 0)}**"
            )
            for w in marks_val.get("warnings", []):
                st.warning(w)
            st.markdown("**Preview (Cleaned Marks)**")
            st.dataframe(st.session_state["clean_marks_df"].head(12), width="stretch", height=240)
            if not marks_val.get("invalid_df", pd.DataFrame()).empty:
                st.markdown("**Flagged Invalid Marks Rows**")
                st.dataframe(marks_val["invalid_df"], width="stretch", height=160)
            if not marks_val.get("duplicate_df", pd.DataFrame()).empty:
                st.markdown("**Removed Duplicate (USN, Subject) Marks Rows**")
                st.dataframe(marks_val["duplicate_df"], width="stretch", height=160)

        un_att = merge_info.get("unmatched_att_usns", [])
        un_marks = merge_info.get("unmatched_marks_usns", [])
        if un_att or un_marks:
            st.warning(
                f"Merge Notice — USNs only in Attendance: {len(un_att)} | USNs only in Marks: {len(un_marks)}."
            )


def render_overview_page(
    analyzed_df: pd.DataFrame,
    subject_summary_df: pd.DataFrame,
    kpis: Dict[str, Any],
    warning_att: float,
    low_marks: float,
) -> None:
    """Page A: Executive Overview Dashboard."""
    st.markdown(f'<div class="disclaimer-box">ℹ️ {MONITORING_DISCLAIMER}</div>', unsafe_allow_html=True)

    # Row 1 KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            render_kpi_card("Total Students", str(kpis["total_students"]), st.session_state.get("data_source_label", "")),
            unsafe_allow_html=True,
        )
    with c2:
        att_cls = "kpi-accent-green" if kpis["avg_attendance"] >= warning_att else "kpi-accent-amber"
        st.markdown(
            render_kpi_card("Average Attendance", f"{kpis['avg_attendance']:.1f}%", f"Target >= {warning_att:.0f}%", att_cls),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card("Average Marks", f"{kpis['avg_marks']:.1f}%", f"Pass Rule >= {low_marks:.0f}%", "kpi-accent-blue"),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                f"Below {warning_att:.0f}% Attendance",
                str(kpis["below_att_threshold"]),
                f"{kpis['critical_attendance']} Critical (<65%)",
                "kpi-accent-amber" if kpis["below_att_threshold"] > 0 else "kpi-accent-green",
            ),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            render_kpi_card(
                "Need Academic Support",
                str(kpis["support_needed_count"]),
                f"{kpis['dual_risk_count']} Dual Risk (Att + Marks)",
                "kpi-accent-red" if kpis["support_needed_count"] > 0 else "kpi-accent-green",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Top-Performing Student Highlight + Recent Attendance Updates (Stack)
    col_top, col_recent = st.columns([1.05, 1.45])
    with col_top:
        st.markdown("### 🏆 Top-Performing Student")
        top = kpis.get("top_student")
        if top:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-size:1.25rem; font-weight:800; color:#F8FAFC;">{top['Student_Name']}</div>
                            <div style="color:#38BDF8; font-weight:600; font-size:0.9rem;">USN: {top['USN']}</div>
                        </div>
                        {status_pill("Rank #1", "good")}
                    </div>
                    <hr style="border-color:rgba(148,163,184,0.18); margin:0.85rem 0;">
                    <div style="display:flex; gap:1.5rem;">
                        <div>
                            <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase;">Average Marks</div>
                            <div style="font-size:1.4rem; font-weight:800; color:#4ADE80;">{top['Average_Marks']:.2f}%</div>
                        </div>
                        <div>
                            <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase;">Attendance</div>
                            <div style="font-size:1.4rem; font-weight:800; color:#38BDF8;">{top['Attendance_Percentage']:.2f}%</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No student records loaded.")

    with col_recent:
        st.markdown("### 🕒 Recent Attendance Updates (Stack LIFO)")
        stack: AttendanceStack = st.session_state["att_stack"]
        recent_items = stack.display()[:5]
        if recent_items:
            recent_df = pd.DataFrame(recent_items)[
                ["USN", "Student_Name", "Subject", "Classes_Attended", "Total_Classes", "New_Pct", "action", "timestamp"]
            ]
            recent_df.columns = ["USN", "Student", "Subject", "Attended", "Total", "Pct %", "Event", "Timestamp"]
            st.dataframe(recent_df, width="stretch", height=210, hide_index=True)
        else:
            st.info("No recent attendance modifications recorded in the Stack yet.")

    # Charts Grid
    st.markdown("### 📊 Cohort Analytics & Risk Visualizations")
    ch1, ch2 = st.columns(2)
    with ch1:
        fig1 = plot_attendance_vs_marks_scatter(analyzed_df, att_threshold=warning_att, marks_threshold=low_marks)
        st.pyplot(fig1, width="stretch")
        plt.close(fig1)
    with ch2:
        fig2 = plot_attendance_distribution_pie(analyzed_df)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)

    ch3, ch4 = st.columns(2)
    with ch3:
        fig3 = plot_academic_risk_distribution(analyzed_df)
        st.pyplot(fig3, width="stretch")
        plt.close(fig3)
    with ch4:
        fig4 = plot_attendance_histogram(analyzed_df, threshold=warning_att)
        st.pyplot(fig4, width="stretch")
        plt.close(fig4)

    render_validation_diagnostics()


def render_student_analytics_page(analyzed_df: pd.DataFrame, subject_df: pd.DataFrame) -> None:
    """Page B: Student Analytics with Linear Search by USN & Risk Breakdown."""
    st.markdown("### 🔍 Search Student by USN (Linear Search)")
    st.caption("Uses an explicit O(n) Linear Search implementation across student records.")

    usn_options = [""] + analyzed_df["USN"].tolist() if not analyzed_df.empty else [""]
    scol1, scol2, scol3 = st.columns([2.2, 1.5, 0.9])
    with scol1:
        typed_usn = st.text_input("Enter Student USN", placeholder="e.g., 1ET23CS015", key="search_usn_input")
    with scol2:
        quick_usn = st.selectbox("Or quick-pick USN", options=usn_options, key="quick_usn_pick")
    with scol3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        search_clicked = st.button("Run Linear Search", type="primary", width="stretch")

    query_usn = typed_usn.strip() if typed_usn.strip() else quick_usn

    if search_clicked or query_usn:
        search_res = linear_search_dataframe(analyzed_df, query_usn)
        if search_res["found"]:
            st.success(search_res["message"])
            rec = search_res["record"]

            att_pill_kind = (
                "good" if rec["Attendance_Status"] == "Good"
                else ("warn" if rec["Attendance_Status"] == "Warning" else "crit")
            )
            perf_pill_kind = "good" if rec["Performance_Status"] == "Satisfactory" else "crit"

            st.markdown(
                f"""
                <div class="glass-card">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:1rem; align-items:center;">
                        <div>
                            <div style="font-size:1.35rem; font-weight:800; color:#F8FAFC;">{rec['Student_Name']}</div>
                            <div style="color:#38BDF8; font-weight:600;">USN: {rec['USN']} &nbsp;|&nbsp; Array Index: {search_res['index']} &nbsp;|&nbsp; Comparisons: {search_res['comparisons']}</div>
                        </div>
                        <div style="display:flex; gap:0.5rem; flex-wrap:wrap;">
                            {status_pill(f"Attendance: {rec['Attendance_Status']}", att_pill_kind)}
                            {status_pill(rec['Performance_Status'], perf_pill_kind)}
                            {status_pill(rec['Academic_Risk_Level'], "crit" if rec['Dual_Risk'] else ("warn" if rec['Requires_Support'] else "good"))}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Overall Attendance", f"{rec['Attendance_Percentage']:.2f}%", f"{int(rec['Total_Classes_Attended'])}/{int(rec['Total_Classes_Held'])} classes")
            m2.metric("Average Marks", f"{rec['Average_Marks']:.2f}%", f"{rec['Total_Marks_Obtained']:.0f}/{rec['Total_Maximum_Marks']:.0f}")
            m3.metric("Subjects Enrolled", int(rec["Subjects_Exam_Count"]))
            m4.metric("Dual Risk Indicator", "YES" if rec["Dual_Risk"] else "NO")

            # Subject-wise breakdown for this student
            stu_sub = subject_df[subject_df["USN"] == rec["USN"]].copy()
            if not stu_sub.empty:
                st.markdown("#### Subject-Wise Attendance & Examination Marks")
                disp_cols = [
                    "Subject",
                    "Classes_Attended",
                    "Total_Classes",
                    "Subject_Attendance_Pct",
                    "Marks_Obtained",
                    "Maximum_Marks",
                    "Subject_Marks_Pct",
                ]
                avail_cols = [c for c in disp_cols if c in stu_sub.columns]
                st.dataframe(stu_sub[avail_cols], width="stretch", hide_index=True)

                # Student subject bar chart
                fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=125)
                fig.patch.set_facecolor("#0B1220")
                ax.set_facecolor("#111A2E")
                x = np.arange(len(stu_sub))
                w = 0.36
                ax.bar(x - w / 2, stu_sub["Subject_Attendance_Pct"].fillna(0), width=w, color="#38BDF8", label="Attendance %")
                ax.bar(x + w / 2, stu_sub["Subject_Marks_Pct"].fillna(0), width=w, color="#3B82F6", label="Marks %")
                ax.set_xticks(x)
                ax.set_xticklabels(stu_sub["Subject"], color="#E2E8F0", rotation=12, ha="right")
                ax.tick_params(colors="#94A3B8")
                ax.set_ylim(0, 108)
                ax.set_title(f"{rec['Student_Name']} ({rec['USN']}) — Subject Profile", color="#E2E8F0", fontweight="bold")
                ax.grid(color="#1E293B", linestyle="--", alpha=0.7)
                ax.legend(facecolor="#0B1220", edgecolor="#263449", labelcolor="#E2E8F0")
                for sp in ["top", "right"]:
                    ax.spines[sp].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)
        else:
            st.warning(search_res["message"])

    st.divider()
    st.markdown("### 📋 Student-Wise Attendance, Marks & Risk Directory")
    f1, f2, f3 = st.columns(3)
    with f1:
        risk_filter = st.multiselect(
            "Filter by Academic Risk Level",
            options=sorted(analyzed_df["Academic_Risk_Level"].unique().tolist()) if not analyzed_df.empty else [],
            default=[],
        )
    with f2:
        att_filter = st.multiselect(
            "Filter by Attendance Status",
            options=["Critical", "Warning", "Good"],
            default=[],
        )
    with f3:
        only_dual = st.checkbox("Show Only Dual Risk (Low Attendance & Low Marks)", value=False)

    filtered = analyzed_df.copy()
    if risk_filter:
        filtered = filtered[filtered["Academic_Risk_Level"].isin(risk_filter)]
    if att_filter:
        filtered = filtered[filtered["Attendance_Status"].isin(att_filter)]
    if only_dual:
        filtered = filtered[filtered["Dual_Risk"]]

    st.caption(f"Showing **{len(filtered)}** of **{len(analyzed_df)}** students.")
    st.dataframe(
        filtered[
            [
                "USN",
                "Student_Name",
                "Total_Classes_Attended",
                "Total_Classes_Held",
                "Attendance_Percentage",
                "Attendance_Status",
                "Average_Marks",
                "Performance_Status",
                "Academic_Risk_Level",
            ]
        ],
        width="stretch",
        height=390,
        hide_index=True,
    )


def render_attendance_management_page(analyzed_df: pd.DataFrame, warning_att: float) -> None:
    """Page C: Attendance Upload, FIFO Queue Processing, LIFO Stack Updates & Defaulters."""
    st.markdown("### 📥 Upload or Reload Attendance & Marks Datasets")
    render_dataset_upload_panel(key_prefix="att_mgmt")
    render_validation_diagnostics()

    st.divider()
    queue: AttendanceQueue = st.session_state["att_queue"]
    stack: AttendanceStack = st.session_state["att_stack"]
    clean_att_df: pd.DataFrame = st.session_state["clean_att_df"]

    col_form, col_proc = st.columns([1.15, 1.35])

    with col_form:
        st.markdown("### ➕ Enqueue Attendance Entry (FIFO)")
        subjects = sorted(clean_att_df["Subject"].unique().tolist()) if not clean_att_df.empty else ["Python", "Mathematics", "Data Structures", "Digital Electronics", "Java"]
        usns = sorted(clean_att_df["USN"].unique().tolist()) if not clean_att_df.empty else []

        with st.form("enqueue_attendance_form", clear_on_submit=False):
            selected_usn = st.selectbox("Select Existing USN (or type new below)", options=["-- Custom USN --"] + usns)
            custom_usn = st.text_input("Custom USN (if new)", placeholder="e.g., 1ET23CS121")
            custom_name = st.text_input("Student Name (optional for existing USN)", placeholder="e.g., Aarav Sharma")
            subject = st.selectbox("Subject", options=subjects)
            c_a, c_b = st.columns(2)
            with c_a:
                classes_attended = st.number_input("Classes Attended", min_value=0, max_value=500, value=38, step=1)
            with c_b:
                total_classes = st.number_input("Total Classes", min_value=1, max_value=500, value=50, step=1)

            submitted = st.form_submit_button("Enqueue Entry (FIFO)", type="primary", width="stretch")
            if submitted:
                target_usn = custom_usn.strip().upper() if selected_usn == "-- Custom USN --" else selected_usn
                if not target_usn:
                    st.error("Please select an existing USN or enter a custom USN.")
                elif classes_attended > total_classes:
                    st.error("Validation Error: Classes_Attended cannot exceed Total_Classes.")
                else:
                    # Resolve name if existing
                    resolved_name = custom_name.strip()
                    if not resolved_name and not clean_att_df.empty:
                        match = clean_att_df.loc[clean_att_df["USN"] == target_usn, "Student_Name"]
                        if not match.empty:
                            resolved_name = str(match.iloc[0])
                    queue.enqueue(
                        {
                            "USN": target_usn,
                            "Student_Name": resolved_name or f"Student {target_usn}",
                            "Subject": subject,
                            "Classes_Attended": int(classes_attended),
                            "Total_Classes": int(total_classes),
                        }
                    )
                    st.success(f"Enqueued attendance update for {target_usn} ({subject}) to FIFO queue.")
                    st.rerun()

    with col_proc:
        st.markdown("### ⚙️ Process Attendance Queue & Update Stack")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Dequeue & Apply Next", type="primary", width="stretch", disabled=queue.is_empty()):
                item = queue.dequeue()
                updated_att, event = apply_attendance_update(
                    st.session_state["clean_att_df"],
                    usn=item["USN"],
                    subject=item["Subject"],
                    classes_attended=int(item["Classes_Attended"]),
                    total_classes=int(item["Total_Classes"]),
                    student_name=item.get("Student_Name"),
                    action_label="Queue Dequeue Applied",
                )
                st.session_state["clean_att_df"] = updated_att
                stack.push(event)
                refresh_merged_state()
                st.success(f"Processed {item['USN']} ({item['Subject']}) -> {event['New_Pct']:.2f}% and pushed to Stack.")
                st.rerun()
        with b2:
            if st.button("Process All Pending", width="stretch", disabled=queue.is_empty()):
                processed_n = 0
                while not queue.is_empty():
                    item = queue.dequeue()
                    updated_att, event = apply_attendance_update(
                        st.session_state["clean_att_df"],
                        usn=item["USN"],
                        subject=item["Subject"],
                        classes_attended=int(item["Classes_Attended"]),
                        total_classes=int(item["Total_Classes"]),
                        student_name=item.get("Student_Name"),
                        action_label="Batch Queue Applied",
                    )
                    st.session_state["clean_att_df"] = updated_att
                    stack.push(event)
                    processed_n += 1
                refresh_merged_state()
                st.success(f"Processed {processed_n} queued entries in FIFO order and pushed to Stack.")
                st.rerun()
        with b3:
            if st.button("Pop Latest Stack Log", width="stretch", disabled=stack.is_empty()):
                popped = stack.pop()
                st.info(f"Popped top Stack entry: {popped['USN']} ({popped['Subject']}) — {popped['New_Pct']}%")
                st.rerun()

        q_tab, p_tab, s_tab = st.tabs(
            [
                f"Pending Queue ({queue.size()})",
                f"Processed Entries ({queue.processed_count()})",
                f"Recent Updates Stack ({stack.size()})",
            ]
        )
        with q_tab:
            pending = queue.display()
            if pending:
                st.dataframe(pd.DataFrame(pending), width="stretch", height=220, hide_index=True)
            else:
                st.info("Pending attendance queue is currently empty.")
        with p_tab:
            processed = queue.display_processed()
            if processed:
                st.dataframe(pd.DataFrame(processed), width="stretch", height=220, hide_index=True)
            else:
                st.info("No queue entries have been processed yet.")
        with s_tab:
            stk = stack.display()
            if stk:
                st.dataframe(pd.DataFrame(stk), width="stretch", height=220, hide_index=True)
            else:
                st.info("Recent updates stack is empty.")

    st.divider()
    st.markdown(f"### 🚨 Students Below {warning_att:.0f}% Attendance Threshold")
    defaulters_df = get_defaulters(analyzed_df, threshold=warning_att)
    st.caption(f"Identified **{len(defaulters_df)}** student(s) below {warning_att:.0f}% overall attendance.")
    if not defaulters_df.empty:
        st.dataframe(
            defaulters_df[
                [
                    "USN",
                    "Student_Name",
                    "Total_Classes_Attended",
                    "Total_Classes_Held",
                    "Attendance_Percentage",
                    "Attendance_Status",
                    "Average_Marks",
                    "Academic_Risk_Level",
                ]
            ],
            width="stretch",
            height=340,
            hide_index=True,
        )
    else:
        st.success(f"All students meet the {warning_att:.0f}% attendance threshold!")


def render_performance_analysis_page(
    analyzed_df: pd.DataFrame,
    subject_summary_df: pd.DataFrame,
) -> None:
    """Page D: Subject Performance, Selection Sort Ranking & Top 10 Performers."""
    st.markdown("### 📚 Subject-Wise Academic Performance")
    c_tbl, c_chart = st.columns([1.05, 1.25])
    with c_tbl:
        st.dataframe(subject_summary_df, width="stretch", height=260, hide_index=True)
    with c_chart:
        fig_sub = plot_subject_average_marks(subject_summary_df)
        st.pyplot(fig_sub, width="stretch")
        plt.close(fig_sub)

    st.divider()
    st.markdown("### 🏅 Student Ranking via Explicit Selection Sort")
    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1.6])
    with ctrl1:
        sort_metric = st.selectbox(
            "Rank Metric",
            options=["Average_Marks", "Attendance_Percentage"],
            format_func=lambda x: "Average Marks (%)" if x == "Average_Marks" else "Attendance Percentage (%)",
        )
    with ctrl2:
        sort_order = st.radio(
            "Sort Order",
            options=["Descending (Highest First)", "Ascending (Lowest First)"],
            horizontal=True,
        )
    with ctrl3:
        st.caption(
            "Selection Sort repeatedly scans the unsorted suffix to find the minimum/maximum "
            "element and performs at most one swap per pass (O(n²) comparisons, O(n) swaps)."
        )

    ascending = sort_order.startswith("Ascending")
    records = analyzed_df.to_dict(orient="records")
    sort_result = selection_sort_students(records, key=sort_metric, ascending=ascending, capture_steps=True)
    sorted_df = pd.DataFrame(sort_result["sorted_records"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Selection Sort Passes", sort_result["passes"])
    m2.metric("Total Comparisons", f"{sort_result['comparisons']:,}")
    m3.metric("Total Swaps", sort_result["swaps"])

    with st.expander("Inspect Selection Sort Pass-by-Pass Execution Trace (First 25 Passes)", expanded=False):
        if sort_result["steps"]:
            st.dataframe(pd.DataFrame(sort_result["steps"]), width="stretch", height=280, hide_index=True)

    # Top 10 Performers always ranked descending by Average_Marks
    top_10_list = get_top_performers(records, top_n=10, key="Average_Marks")
    top_10_df = pd.DataFrame(top_10_list)

    t_col, g_col = st.columns([1.0, 1.2])
    with t_col:
        st.markdown("#### 🌟 Top 10 Performers (by Average Marks)")
        if not top_10_df.empty:
            st.dataframe(
                top_10_df[["Rank", "USN", "Student_Name", "Average_Marks", "Attendance_Percentage", "Academic_Risk_Level"]],
                width="stretch",
                height=390,
                hide_index=True,
            )
    with g_col:
        fig_top = plot_top_10_performers(top_10_df)
        st.pyplot(fig_top, width="stretch")
        plt.close(fig_top)

    st.markdown(f"#### Complete Ranked Student Leaderboard ({'Ascending' if ascending else 'Descending'})")
    if not sorted_df.empty:
        st.dataframe(
            sorted_df[
                [
                    "Rank",
                    "USN",
                    "Student_Name",
                    "Average_Marks",
                    "Attendance_Percentage",
                    "Attendance_Status",
                    "Performance_Status",
                    "Academic_Risk_Level",
                ]
            ],
            width="stretch",
            height=340,
            hide_index=True,
        )

    # Performance Comparison: On Track vs Needs Support
    if not analyzed_df.empty:
        st.markdown("#### ⚖️ Performance Comparison: On Track vs. Support Needed")
        comp_df = (
            analyzed_df.assign(Cohort=np.where(analyzed_df["Requires_Support"], "Requires Academic Support", "On Track"))
            .groupby("Cohort", as_index=False)
            .agg(
                Students=("USN", "count"),
                Mean_Attendance=("Attendance_Percentage", "mean"),
                Mean_Marks=("Average_Marks", "mean"),
                Median_Marks=("Average_Marks", "median"),
            )
        )
        for col in ["Mean_Attendance", "Mean_Marks", "Median_Marks"]:
            comp_df[col] = np.round(comp_df[col], 2)
        st.dataframe(comp_df, width="stretch", hide_index=True)


def render_data_structures_lab_page() -> None:
    """Page E: Interactive Stack (LIFO) and Queue (FIFO) Laboratory."""
    st.markdown("### 🧪 Interactive Data Structures Laboratory")
    st.caption(
        "Experiment directly with live **Stack (LIFO)** and **Queue (FIFO)** instances backed by `collections.deque`."
    )

    stack: AttendanceStack = st.session_state["att_stack"]
    queue: AttendanceQueue = st.session_state["att_queue"]

    col_stk, col_que = st.columns(2)

    # ---- STACK (LIFO) ----
    with col_stk:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 📚 Stack — LIFO (Last-In, First-Out)")
        st.caption("Maintains recent attendance modifications. `PUSH` adds to TOP; `POP` removes from TOP.")

        with st.form("lab_stack_form"):
            s_usn = st.text_input("USN", value="1ET23CS042", key="lab_stk_usn")
            s_name = st.text_input("Student Name", value="Lab Student", key="lab_stk_name")
            s_sub = st.selectbox("Subject", ["Python", "Mathematics", "Data Structures", "Digital Electronics", "Java"], key="lab_stk_sub")
            s1, s2 = st.columns(2)
            with s1:
                s_att = st.number_input("Attended", min_value=0, max_value=100, value=40, key="lab_stk_att")
            with s2:
                s_tot = st.number_input("Total", min_value=1, max_value=100, value=50, key="lab_stk_tot")

            if st.form_submit_button("PUSH onto Stack", type="primary", width="stretch"):
                if s_att > s_tot:
                    st.error("Attended cannot exceed Total classes.")
                else:
                    pct = round((s_att / s_tot) * 100.0, 2)
                    entry = stack.push(
                        {
                            "USN": s_usn.strip().upper(),
                            "Student_Name": s_name.strip(),
                            "Subject": s_sub,
                            "Classes_Attended": int(s_att),
                            "Total_Classes": int(s_tot),
                            "New_Pct": pct,
                            "action": "Manual Lab PUSH",
                        }
                    )
                    st.session_state["lab_stack_feedback"] = f"PUSHED to TOP: {entry['USN']} ({entry['Subject']}) — {pct}%"
                    st.rerun()

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("PEEK Top", width="stretch", key="lab_stk_peek"):
                top = stack.peek()
                if top:
                    st.session_state["lab_stack_feedback"] = f"PEEK Top: {top['USN']} | {top['Subject']} | {top['New_Pct']}% ({top['timestamp']})"
                else:
                    st.session_state["lab_stack_feedback"] = "Stack is empty — nothing to PEEK."
        with b2:
            if st.button("POP Top", width="stretch", key="lab_stk_pop"):
                try:
                    popped = stack.pop()
                    st.session_state["lab_stack_feedback"] = f"POPPED from TOP: {popped['USN']} | {popped['Subject']} | {popped['New_Pct']}%"
                    st.rerun()
                except IndexError as exc:
                    st.session_state["lab_stack_feedback"] = str(exc)
        with b3:
            if st.button("CLEAR Stack", width="stretch", key="lab_stk_clear"):
                stack.clear()
                st.session_state["lab_stack_feedback"] = "Stack cleared."
                st.rerun()

        if "lab_stack_feedback" in st.session_state:
            st.info(st.session_state["lab_stack_feedback"])

        st.markdown(f"**Stack Display (Size: {stack.size()} | Top → Bottom):**")
        items = stack.display()
        if items:
            for idx, item in enumerate(items[:6]):
                badge = "🔝 TOP" if idx == 0 else f"#{idx + 1}"
                cls_extra = "ds-node-top" if idx == 0 else ""
                st.markdown(
                    f'<div class="ds-node {cls_extra}"><b>{badge}</b> &nbsp; {item["USN"]} ({item["Student_Name"]}) — '
                    f'{item["Subject"]}: {item["Classes_Attended"]}/{item["Total_Classes"]} ({item["New_Pct"]}%) '
                    f'<span style="color:#94A3B8; float:right;">{item["action"]}</span></div>',
                    unsafe_allow_html=True,
                )
            if len(items) > 6:
                st.caption(f"... and {len(items) - 6} older entry/entries below.")
        else:
            st.caption("Stack is currently empty.")
        st.markdown("</div>", unsafe_allow_html=True)

    # ---- QUEUE (FIFO) ----
    with col_que:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 🚶 Queue — FIFO (First-In, First-Out)")
        st.caption("Buffers incoming attendance entries. `ENQUEUE` adds to REAR; `DEQUEUE` processes FRONT.")

        with st.form("lab_queue_form"):
            q_usn = st.text_input("USN", value="1ET23CS088", key="lab_que_usn")
            q_name = st.text_input("Student Name", value="Queue Student", key="lab_que_name")
            q_sub = st.selectbox("Subject", ["Python", "Mathematics", "Data Structures", "Digital Electronics", "Java"], key="lab_que_sub")
            q1, q2 = st.columns(2)
            with q1:
                q_att = st.number_input("Attended", min_value=0, max_value=100, value=35, key="lab_que_att")
            with q2:
                q_tot = st.number_input("Total", min_value=1, max_value=100, value=50, key="lab_que_tot")

            if st.form_submit_button("ENQUEUE Entry", type="primary", width="stretch"):
                if q_att > q_tot:
                    st.error("Attended cannot exceed Total classes.")
                else:
                    entry = queue.enqueue(
                        {
                            "USN": q_usn.strip().upper(),
                            "Student_Name": q_name.strip(),
                            "Subject": q_sub,
                            "Classes_Attended": int(q_att),
                            "Total_Classes": int(q_tot),
                        }
                    )
                    st.session_state["lab_queue_feedback"] = f"ENQUEUED at REAR: {entry['USN']} ({entry['Subject']})"
                    st.rerun()

        qb1, qb2, qb3 = st.columns(3)
        with qb1:
            if st.button("FRONT Inspect", width="stretch", key="lab_que_front"):
                front_item = queue.front()
                if front_item:
                    st.session_state["lab_queue_feedback"] = f"FRONT of Queue: {front_item['USN']} | {front_item['Subject']} ({front_item['Classes_Attended']}/{front_item['Total_Classes']})"
                else:
                    st.session_state["lab_queue_feedback"] = "Queue is empty — no FRONT element."
        with qb2:
            if st.button("DEQUEUE Process", width="stretch", key="lab_que_deq"):
                try:
                    deq_item = queue.dequeue()
                    # Also apply if USN exists or add smoothly so dataset stays consistent
                    updated_att, event = apply_attendance_update(
                        st.session_state["clean_att_df"],
                        usn=deq_item["USN"],
                        subject=deq_item["Subject"],
                        classes_attended=int(deq_item["Classes_Attended"]),
                        total_classes=int(deq_item["Total_Classes"]),
                        student_name=deq_item.get("Student_Name"),
                        action_label="Lab Queue DEQUEUE",
                    )
                    st.session_state["clean_att_df"] = updated_att
                    stack.push(event)
                    refresh_merged_state()
                    st.session_state["lab_queue_feedback"] = (
                        f"DEQUEUED from FRONT & applied: {deq_item['USN']} ({deq_item['Subject']}) -> {event['New_Pct']}%"
                    )
                    st.rerun()
                except IndexError as exc:
                    st.session_state["lab_queue_feedback"] = str(exc)
        with qb3:
            if st.button("CLEAR Queue", width="stretch", key="lab_que_clear"):
                queue.clear()
                st.session_state["lab_queue_feedback"] = "Queue cleared (pending & processed)."
                st.rerun()

        if "lab_queue_feedback" in st.session_state:
            st.info(st.session_state["lab_queue_feedback"])

        st.markdown(f"**Pending Queue Display (Size: {queue.size()} | Front → Rear):**")
        q_items = queue.display()
        if q_items:
            for idx, item in enumerate(q_items[:6]):
                badge = "➡️ FRONT" if idx == 0 else ("🔚 REAR" if idx == len(q_items) - 1 else f"#{idx + 1}")
                cls_extra = "ds-node-top" if idx == 0 else ""
                st.markdown(
                    f'<div class="ds-node {cls_extra}"><b>{badge}</b> &nbsp; {item["USN"]} ({item["Student_Name"]}) — '
                    f'{item["Subject"]}: {item["Classes_Attended"]}/{item["Total_Classes"]}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Pending queue is empty.")

        st.markdown(f"**Recently Processed (Total: {queue.processed_count()}):**")
        proc_items = queue.display_processed()[:4]
        if proc_items:
            st.dataframe(pd.DataFrame(proc_items)[["USN", "Subject", "Classes_Attended", "Total_Classes", "processed_at"]], width="stretch", hide_index=True)
        else:
            st.caption("No processed queue items yet.")
        st.markdown("</div>", unsafe_allow_html=True)


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without extra dependencies."""
    if df.empty:
        return "_No records available._"
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _build_academic_summary_markdown(
    kpis: Dict[str, Any],
    subject_summary_df: pd.DataFrame,
    top_10_df: pd.DataFrame,
    defaulters_df: pd.DataFrame,
    warning_att: float,
    low_marks: float,
) -> str:
    """Create a complete academic summary report in Markdown format."""
    top = kpis.get("top_student") or {}
    lines = [
        "# EduTrack AI — Complete Academic Monitoring Summary",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"> **Disclaimer:** {MONITORING_DISCLAIMER}",
        "",
        "## 1. Cohort KPIs",
        f"- **Total Students:** {kpis['total_students']}",
        f"- **Average Attendance:** {kpis['avg_attendance']:.2f}%",
        f"- **Average Marks:** {kpis['avg_marks']:.2f}%",
        f"- **Students Below {warning_att:.0f}% Attendance:** {kpis['below_att_threshold']} (Critical <65%: {kpis['critical_attendance']})",
        f"- **Students Below {low_marks:.0f}% Marks:** {kpis['low_marks_count']}",
        f"- **Dual Risk Students (Low Attendance & Low Marks):** {kpis['dual_risk_count']}",
        f"- **Total Students Requiring Academic Support:** {kpis['support_needed_count']}",
        f"- **Top Performer:** {top.get('Student_Name', 'N/A')} ({top.get('USN', 'N/A')}) — {top.get('Average_Marks', 0):.2f}% Marks, {top.get('Attendance_Percentage', 0):.2f}% Attendance",
        "",
        "## 2. Subject-Wise Summary",
    ]
    if not subject_summary_df.empty:
        lines.append(_df_to_markdown_table(subject_summary_df))
    lines.extend(["", "## 3. Top 10 Performers"])
    if not top_10_df.empty:
        lines.append(_df_to_markdown_table(top_10_df[["Rank", "USN", "Student_Name", "Average_Marks", "Attendance_Percentage"]]))
    lines.extend(["", f"## 4. Attendance Defaulters (< {warning_att:.0f}%)"])
    if not defaulters_df.empty:
        lines.append(
            _df_to_markdown_table(
                defaulters_df[["USN", "Student_Name", "Attendance_Percentage", "Average_Marks", "Academic_Risk_Level"]].head(25)
            )
        )
    else:
        lines.append("No students below the attendance threshold.")
    return "\n".join(lines)


def render_reports_page(
    analyzed_df: pd.DataFrame,
    subject_summary_df: pd.DataFrame,
    kpis: Dict[str, Any],
    warning_att: float,
    low_marks: float,
) -> None:
    """Page F: CSV & Summary Report Generation and Downloads."""
    st.markdown("### 📄 Academic Reports & Export Center")
    st.caption("Download clean CSV exports or archive reports directly to the project `reports/` directory.")

    defaulters_df = get_defaulters(analyzed_df, threshold=warning_att)
    top_10_df = pd.DataFrame(get_top_performers(analyzed_df.to_dict(orient="records"), top_n=10, key="Average_Marks"))

    # Filtered report builder
    st.markdown("#### 1. Custom Filtered Report Builder")
    fc1, fc2 = st.columns(2)
    with fc1:
        selected_risks = st.multiselect(
            "Filter by Academic Risk Level",
            options=sorted(analyzed_df["Academic_Risk_Level"].unique().tolist()) if not analyzed_df.empty else [],
            default=[],
            key="rep_risk_filter",
        )
    with fc2:
        min_att, max_att = st.slider("Attendance % Range", 0, 100, (0, 100), key="rep_att_range")

    filtered_df = analyzed_df.copy()
    if selected_risks:
        filtered_df = filtered_df[filtered_df["Academic_Risk_Level"].isin(selected_risks)]
    filtered_df = filtered_df[
        (filtered_df["Attendance_Percentage"] >= min_att)
        & (filtered_df["Attendance_Percentage"] <= max_att)
    ]

    st.caption(f"Filtered report contains **{len(filtered_df)}** student record(s).")

    # Summary markdown
    summary_md = _build_academic_summary_markdown(
        kpis, subject_summary_df, top_10_df, defaulters_df, warning_att, low_marks
    )

    st.markdown("#### 2. Download Reports")
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        st.download_button(
            "Full Student Report (CSV)",
            data=analyzed_df.to_csv(index=False).encode("utf-8"),
            file_name="edutrack_full_student_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Filtered Report (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="edutrack_filtered_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        st.download_button(
            "Defaulters List (CSV)",
            data=defaulters_df.to_csv(index=False).encode("utf-8"),
            file_name="edutrack_attendance_defaulters.csv",
            mime="text/csv",
            width="stretch",
        )
    with d4:
        st.download_button(
            "Top 10 Performers (CSV)",
            data=top_10_df.to_csv(index=False).encode("utf-8"),
            file_name="edutrack_top_10_performers.csv",
            mime="text/csv",
            width="stretch",
        )
    with d5:
        st.download_button(
            "Academic Summary (MD)",
            data=summary_md.encode("utf-8"),
            file_name="edutrack_academic_summary.md",
            mime="text/markdown",
            width="stretch",
        )

    if st.button("Save All Reports to `reports/` Folder", type="primary"):
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        analyzed_df.to_csv(REPORTS_DIR / "full_student_report.csv", index=False)
        filtered_df.to_csv(REPORTS_DIR / "filtered_report.csv", index=False)
        defaulters_df.to_csv(REPORTS_DIR / "attendance_defaulters.csv", index=False)
        top_10_df.to_csv(REPORTS_DIR / "top_10_performers.csv", index=False)
        (REPORTS_DIR / "academic_summary.md").write_text(summary_md, encoding="utf-8")
        st.success(f"Saved 5 report files to `{REPORTS_DIR}`.")

    with st.expander("Preview Complete Academic Summary Report", expanded=True):
        st.markdown(summary_md)


def main() -> None:
    inject_custom_css()
    initialize_session_state()

    # Sidebar Navigation & Controls
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem 0;">
                <div style="font-size:1.35rem; font-weight:800; color:#F8FAFC;">🎓 EduTrack AI</div>
                <div style="font-size:0.8rem; color:#38BDF8; font-weight:600;">Attendance & Academic Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "A. Overview",
                "B. Student Analytics",
                "C. Attendance Management",
                "D. Performance Analysis",
                "E. Data Structures Lab",
                "F. Reports",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        with st.expander("⚙️ Academic Monitoring Rules", expanded=False):
            critical_att = st.slider("Critical Attendance (< %)", 40, 74, 65)
            warning_att = st.slider("Warning Attendance (< %)", critical_att + 1, 90, max(75, critical_att + 1))
            low_marks = st.slider("Low Marks Warning (< %)", 20, 60, 40)

        with st.expander("📂 Dataset Upload & Samples", expanded=False):
            render_dataset_upload_panel(key_prefix="sidebar")

        stack: AttendanceStack = st.session_state["att_stack"]
        queue: AttendanceQueue = st.session_state["att_queue"]
        st.divider()
        st.caption(
            f"**Live DS Status**  \n"
            f"• Queue Pending: **{queue.size()}** | Processed: **{queue.processed_count()}**  \n"
            f"• Stack Updates: **{stack.size()}**"
        )

    # Top Hero Header
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Educational Data Analytics Platform</div>
            <div class="hero-title">EduTrack AI – Student Attendance Monitoring & Academic Performance Dashboard</div>
            <p class="hero-subtitle">
                Rule-based academic monitoring powered by Pandas merging, NumPy aggregations, Matplotlib analytics,
                collections.deque Stack &amp; Queue pipelines, Linear Search, and Selection Sort.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    student_df: pd.DataFrame = st.session_state.get("student_df", pd.DataFrame())
    subject_df: pd.DataFrame = st.session_state.get("subject_df", pd.DataFrame())

    if student_df.empty:
        st.warning("No merged student records are available. Upload valid Attendance and Marks files to begin.")
        render_dataset_upload_panel(key_prefix="empty_state")
        return

    analyzed_df = apply_academic_risk_rules(
        student_df,
        critical_att_threshold=float(critical_att),
        warning_att_threshold=float(warning_att),
        low_marks_threshold=float(low_marks),
    )
    subject_summary_df = compute_subject_summary(subject_df)
    kpis = compute_kpis(analyzed_df, warning_att_threshold=float(warning_att), low_marks_threshold=float(low_marks))

    if page == "A. Overview":
        render_overview_page(analyzed_df, subject_summary_df, kpis, float(warning_att), float(low_marks))
    elif page == "B. Student Analytics":
        render_student_analytics_page(analyzed_df, subject_df)
    elif page == "C. Attendance Management":
        render_attendance_management_page(analyzed_df, float(warning_att))
    elif page == "D. Performance Analysis":
        render_performance_analysis_page(analyzed_df, subject_summary_df)
    elif page == "E. Data Structures Lab":
        render_data_structures_lab_page()
    elif page == "F. Reports":
        render_reports_page(analyzed_df, subject_summary_df, kpis, float(warning_att), float(low_marks))


if __name__ == "__main__":
    main()
