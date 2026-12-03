# EduTrack AI – Student Attendance Monitoring & Academic Performance Dashboard

## 1. Project Overview
**EduTrack AI** is an educational data analytics platform built with Python and Streamlit to monitor student attendance and examination performance. It ingests CSV and Excel datasets, validates and cleans records, merges attendance and marks by USN, computes cohort and subject-level analytics, applies configurable rule-based academic monitoring indicators, and exposes interactive data structures and algorithms in a dark-navy SaaS interface.

> **Important Scope Note:** EduTrack AI is an educational data analytics and rule-based monitoring project, **not** a scientifically validated AI prediction system. Risk indicators are driven by transparent, configurable threshold rules.

---

## 2. Problem Statement
Academic institutions often track attendance registers and examination scores in separate spreadsheets, making it tedious to spot students who are simultaneously falling behind in class participation and academic performance. EduTrack AI unifies both datasets, detects data-quality anomalies (missing values, duplicates, out-of-range marks/sessions), and surfaces actionable monitoring insights alongside classic computer science data structures and algorithms.

---

## 3. Key Features
- **Multi-Format Data Import & Validation:** Upload `.csv`, `.xlsx`, or `.xls` files for attendance and examination marks; validates USNs, names, subjects, session counts, and maximum marks; detects duplicate `(USN, Subject)` entries and inconsistent names; imputes missing values using a documented subject-median method; displays dataset previews and clean validation reports without crashing.
- **120-Student Sample Datasets:** Built-in realistic datasets (`data/sample_attendance.csv` and `data/sample_marks.csv`) covering 120 students across 5 subjects (`Python`, `Mathematics`, `Data Structures`, `Digital Electronics`, `Java`), downloadable directly from the UI.
- **Rule-Based Academic Risk Monitoring:** Configurable thresholds for Critical Attendance (`< 65%`), Warning Attendance (`65% to < 75%`), Good Attendance (`>= 75%`), Low Marks Warning (`< 40%`), and Dual Risk (low attendance + low marks).
- **Interactive Visualizations (Matplotlib):**
  - Attendance vs. Average Marks Scatter Plot (Risk Quadrant)
  - Subject-Wise Average Marks Bar Chart
  - Attendance Status Distribution Donut/Pie Chart
  - Top 10 Performers Horizontal Bar Chart
  - Academic Risk Distribution Bar Chart
  - Attendance Percentage Distribution Histogram
- **6-View SaaS Dashboard:** Overview, Student Analytics, Attendance Management, Performance Analysis, Data Structures Lab, and Reports Export Center.
- **Exportable Reports:** Download complete student reports, custom filtered reports, attendance defaulter lists, Top 10 performers, and Markdown academic summaries (with optional archival to `reports/`).

---

## 4. Technologies Used
- **Language:** Python 3.10+
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy, OpenPyXL (Excel support)
- **Visualizations:** Matplotlib
- **Data Structures & Algorithms:** `collections.deque`, standard Python

---

## 5. Data Structures Implemented
- **Stack (`modules/stack.py` — `AttendanceStack`):** Backed by `collections.deque` (LIFO). Maintains recently updated attendance records with `PUSH`, `POP`, `PEEK`, and `DISPLAY` operations.
- **Queue (`modules/queue.py` — `AttendanceQueue`):** Backed by `collections.deque` (FIFO). Buffers incoming attendance entries and processes them sequentially via `ENQUEUE`, `DEQUEUE`, `FRONT`, and `DISPLAY`, tracking both pending and processed entries.

---

## 6. Algorithms Implemented
- **Linear Search (`modules/searching.py` — `linear_search_by_usn`):** Standard Python `O(n)` sequential scan by USN with exact comparison counts, array index reporting, and meaningful not-found messages.
- **Selection Sort (`modules/sorting.py` — `selection_sort_students`):** Explicit Python `O(n^2)` Selection Sort supporting both ascending and descending order, pass-by-pass execution tracing (comparisons, swaps, selected element), and Top 10 performer ranking.

---

## 7. Project Structure
```text
edutrack_ai/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── assets/
│   └── styles.css
├── data/
│   ├── sample_attendance.csv
│   └── sample_marks.csv
├── modules/
│   ├── __init__.py
│   ├── analytics.py
│   ├── attendance.py
│   ├── data_processing.py
│   ├── queue.py
│   ├── searching.py
│   ├── sorting.py
│   ├── stack.py
│   └── visualizations.py
└── reports/
```

---

## 8. Installation & Execution Instructions

1. **Navigate to the project directory:**
   ```bash
   cd edutrack_ai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## 9. Dataset Format

### Attendance Dataset (`sample_attendance.csv`)
| Column | Description | Validation Rule |
|---|---|---|
| `USN` | University Seat Number | Non-empty, normalized uppercase |
| `Student_Name` | Full name of student | Non-empty string |
| `Subject` | Course / subject name | Non-empty string |
| `Classes_Attended` | Sessions attended | `0 <= Classes_Attended <= Total_Classes` (missing values imputed via subject median rate) |
| `Total_Classes` | Total sessions held | Must be `> 0` |

### Examination Marks Dataset (`sample_marks.csv`)
| Column | Description | Validation Rule |
|---|---|---|
| `USN` | University Seat Number | Non-empty, normalized uppercase |
| `Student_Name` | Full name of student | Non-empty string |
| `Subject` | Course / subject name | Non-empty string |
| `Marks_Obtained` | Score achieved | `0 <= Marks_Obtained <= Maximum_Marks` |
| `Maximum_Marks` | Maximum possible marks | Must be `> 0` |

---

## 10. Screenshots
*(Capture and add screenshots after launching `streamlit run app.py`:)*
- **Overview Dashboard:** KPI summary cards, recent LIFO stack updates, risk scatter & distribution charts.
- **Student Analytics:** Linear Search by USN, student profile card, subject breakdown chart.
- **Attendance Management & Data Structures Lab:** FIFO queue processing, LIFO stack tower, defaulter list.
- **Performance Analysis & Reports:** Selection Sort leaderboard, Top 10 chart, downloadable CSV/Markdown exports.

---

## 11. Limitations & Future Enhancements
- **Limitations:**
  - Uses configurable rule-based academic thresholds rather than trained statistical or machine-learning predictive models.
  - Session state is in-memory per browser session unless exported to `reports/`.
- **Future Enhancements:**
  - Persistent SQLite/PostgreSQL backend for multi-semester historical tracking.
  - Automated email/SMS alert hooks for faculty mentors when dual-risk thresholds are crossed.
  - Role-based authentication for faculty, HODs, and academic advisors.
