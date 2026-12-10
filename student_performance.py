import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Student Performance Analytics and Management System",
    layout="wide"
)

DATASET_PATH = "C:/Users/Acer/Downloads/StudentPerformanceFactors.csv"
DB_PATH = "student_performance.db"


@st.cache_data
def load_and_process_data(file_path):
    raw_df = pd.read_csv(file_path)
    missing_before = raw_df.isnull().sum()
    df = raw_df.copy()

    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    exam_scores = df["Exam_Score"].to_numpy(dtype=float)
    hours_studied = df["Hours_Studied"].to_numpy(dtype=float)

    df["Study_Efficiency"] = np.where(
        hours_studied > 0,
        np.round(exam_scores / hours_studied, 2),
        0.0
    )

    conditions = [
        exam_scores >= 80,
        (exam_scores >= 60) & (exam_scores <= 79),
        exam_scores < 60
    ]
    choices = ["Excellent", "Good", "Needs Improvement"]
    df["Performance_Category"] = np.select(conditions, choices, default="Needs Improvement")

    return raw_df, df, missing_before


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_database(df, force_reset=False):
    conn = get_connection()
    cursor = conn.cursor()

    if force_reset:
        cursor.execute("DROP TABLE IF EXISTS students")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            Student_ID TEXT PRIMARY KEY,
            Gender TEXT,
            Hours_Studied REAL,
            Attendance REAL,
            Parental_Involvement TEXT,
            Access_to_Resources TEXT,
            Motivation_Level TEXT,
            Exam_Score REAL,
            Study_Efficiency REAL,
            Performance_Category TEXT
        )
    """)

    cursor.execute("SELECT COUNT(*) FROM students")
    count = cursor.fetchone()[0]

    if count == 0:
        records = []
        for idx, row in df.reset_index(drop=True).iterrows():
            student_id = f"STU{idx + 1:04d}"
            records.append((
                student_id,
                str(row["Gender"]),
                float(row["Hours_Studied"]),
                float(row["Attendance"]),
                str(row["Parental_Involvement"]),
                str(row["Access_to_Resources"]),
                str(row["Motivation_Level"]),
                float(row["Exam_Score"]),
                float(row["Study_Efficiency"]),
                str(row["Performance_Category"])
            ))

        cursor.executemany("""
            INSERT INTO students (
                Student_ID, Gender, Hours_Studied, Attendance,
                Parental_Involvement, Access_to_Resources,
                Motivation_Level, Exam_Score, Study_Efficiency,
                Performance_Category
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, records)
        conn.commit()

    conn.close()


def fetch_all_students():
    conn = get_connection()
    df_db = pd.read_sql_query("SELECT * FROM students", conn)
    conn.close()
    return df_db


def search_student(student_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students WHERE Student_ID = ?", (student_id.strip(),))
    rows = cursor.fetchall()
    cols = [desc[0] for desc in cursor.description]
    conn.close()
    return pd.DataFrame(rows, columns=cols)


def insert_student(student_id, gender, hours, attendance, parental, resources, motivation, score):
    efficiency = round(score / hours, 2) if hours > 0 else 0.0
    if score >= 80:
        category = "Excellent"
    elif score >= 60:
        category = "Good"
    else:
        category = "Needs Improvement"

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO students (
            Student_ID, Gender, Hours_Studied, Attendance,
            Parental_Involvement, Access_to_Resources,
            Motivation_Level, Exam_Score, Study_Efficiency,
            Performance_Category
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        student_id.strip(), gender, float(hours), float(attendance),
        parental, resources, motivation, float(score),
        float(efficiency), category
    ))
    conn.commit()
    conn.close()


def update_student(student_id, hours, attendance, parental, resources, motivation, score):
    efficiency = round(score / hours, 2) if hours > 0 else 0.0
    if score >= 80:
        category = "Excellent"
    elif score >= 60:
        category = "Good"
    else:
        category = "Needs Improvement"

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE students
        SET Hours_Studied = ?,
            Attendance = ?,
            Parental_Involvement = ?,
            Access_to_Resources = ?,
            Motivation_Level = ?,
            Exam_Score = ?,
            Study_Efficiency = ?,
            Performance_Category = ?
        WHERE Student_ID = ?
    """, (
        float(hours), float(attendance), parental,
        resources, motivation, float(score),
        float(efficiency), category, student_id.strip()
    ))
    updated_rows = cursor.rowcount
    conn.commit()
    conn.close()
    return updated_rows


def delete_student(student_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM students WHERE Student_ID = ?", (student_id.strip(),))
    deleted_rows = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted_rows


st.title("Student Performance Analytics and Management System")

with st.sidebar:
    st.header("Dataset Configuration")
    dataset_input = st.text_input("CSV Dataset Path", value=DATASET_PATH)

if not os.path.exists(dataset_input):
    st.error(f"Dataset file not found at: {dataset_input}")
    st.stop()

raw_df, df, missing_before = load_and_process_data(dataset_input)
init_database(df, force_reset=False)

tab1, tab2, tab3 = st.tabs([
    "1. NumPy & Pandas Analysis",
    "2. Data Exploration & Visualization",
    "3. SQLite Database Operations"
])

with tab1:
    st.subheader("First 10 Student Records")
    st.dataframe(raw_df.head(10), use_container_width=True)

    st.subheader("Dataset Information & Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", raw_df.shape[0])
    col2.metric("Total Columns", raw_df.shape[1])
    col3.metric("Total Missing Values Handled", int(missing_before.sum()))

    info_df = pd.DataFrame({
        "Column Name": raw_df.columns,
        "Data Type": raw_df.dtypes.astype(str).values,
        "Missing Before": missing_before.values,
        "Missing After": df[raw_df.columns].isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("NumPy Numerical Computations")
    scores_np = df["Exam_Score"].to_numpy(dtype=float)
    hours_np = df["Hours_Studied"].to_numpy(dtype=float)
    corr_matrix = np.corrcoef(hours_np, scores_np)

    numpy_stats = pd.DataFrame({
        "Metric": [
            "Mean", "Median", "Standard Deviation",
            "Minimum", "Maximum", "25th Percentile", "75th Percentile"
        ],
        "Exam_Score": [
            round(float(np.mean(scores_np)), 2),
            round(float(np.median(scores_np)), 2),
            round(float(np.std(scores_np)), 2),
            round(float(np.min(scores_np)), 2),
            round(float(np.max(scores_np)), 2),
            round(float(np.percentile(scores_np, 25)), 2),
            round(float(np.percentile(scores_np, 75)), 2)
        ],
        "Hours_Studied": [
            round(float(np.mean(hours_np)), 2),
            round(float(np.median(hours_np)), 2),
            round(float(np.std(hours_np)), 2),
            round(float(np.min(hours_np)), 2),
            round(float(np.max(hours_np)), 2),
            round(float(np.percentile(hours_np, 25)), 2),
            round(float(np.percentile(hours_np, 75)), 2)
        ]
    })
    st.dataframe(numpy_stats, use_container_width=True)
    st.write(f"Pearson Correlation (Hours Studied vs Exam Score): **{corr_matrix[0, 1]:.4f}**")

    st.subheader("Engineered Columns (Study_Efficiency & Performance_Category)")
    st.dataframe(
        df[["Hours_Studied", "Exam_Score", "Study_Efficiency", "Performance_Category"]].head(15),
        use_container_width=True
    )

with tab2:
    st.subheader("Interactive Filters")
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)

    gender_opts = sorted(df["Gender"].dropna().unique().tolist())
    parental_opts = sorted(df["Parental_Involvement"].dropna().unique().tolist())
    resource_opts = sorted(df["Access_to_Resources"].dropna().unique().tolist())
    motivation_opts = sorted(df["Motivation_Level"].dropna().unique().tolist())

    sel_gender = f_col1.multiselect("Gender", gender_opts, default=gender_opts)
    sel_parental = f_col2.multiselect("Parental Involvement", parental_opts, default=parental_opts)
    sel_resources = f_col3.multiselect("Access to Resources", resource_opts, default=resource_opts)
    sel_motivation = f_col4.multiselect("Motivation Level", motivation_opts, default=motivation_opts)

    filtered_df = df[
        (df["Gender"].isin(sel_gender)) &
        (df["Parental_Involvement"].isin(sel_parental)) &
        (df["Access_to_Resources"].isin(sel_resources)) &
        (df["Motivation_Level"].isin(sel_motivation))
    ]

    if filtered_df.empty:
        st.warning("No student records match the selected filters.")
    else:
        st.subheader("Overall Student Statistics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Filtered Students", len(filtered_df))
        m2.metric("Average Exam Score", f"{filtered_df['Exam_Score'].mean():.2f}")
        m3.metric("Average Attendance (%)", f"{filtered_df['Attendance'].mean():.2f}")
        m4.metric("Average Study Hours", f"{filtered_df['Hours_Studied'].mean():.2f}")

        st.subheader("Visualizations")
        c1, c2 = st.columns(2)

        with c1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            gender_avg = filtered_df.groupby("Gender")["Exam_Score"].mean()
            ax1.bar(gender_avg.index, gender_avg.values, color=["steelblue", "coral"])
            ax1.set_title("Average Exam Score by Gender")
            ax1.set_xlabel("Gender")
            ax1.set_ylabel("Average Exam Score")
            for i, v in enumerate(gender_avg.values):
                ax1.text(i, v + 0.5, f"{v:.1f}", ha="center")
            st.pyplot(fig1)
            plt.close(fig1)

        with c2:
            fig2, ax2 = plt.subplots(figsize=(20, 15))
            cat_counts = filtered_df["Performance_Category"].value_counts()
            ax2.pie(
                cat_counts.values,
                labels=cat_counts.index,
                autopct="%1.1f%%",
                startangle=500,
                colors=["mediumseagreen", "goldenrod", "indianred"]
            )
            ax2.set_title("Student Distribution by Performance Category")
            st.pyplot(fig2)
            plt.close(fig2)

        c3, c4 = st.columns(2)

        with c3:
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            ax3.hist(filtered_df["Exam_Score"], bins=15, color="slateblue", edgecolor="black")
            ax3.set_title("Distribution of Student Examination Scores")
            ax3.set_xlabel("Exam Score")
            ax3.set_ylabel("Number of Students")
            st.pyplot(fig3)
            plt.close(fig3)

        with c4:
            fig4, ax4 = plt.subplots(figsize=(6, 4))
            ax4.scatter(
                filtered_df["Hours_Studied"],
                filtered_df["Exam_Score"],
                alpha=0.5,
                color="teal"
            )
            ax4.set_title("Hours Studied vs Exam Score")
            ax4.set_xlabel("Hours Studied")
            ax4.set_ylabel("Exam Score")
            st.pyplot(fig4)
            plt.close(fig4)

        st.subheader("Comparative Summary: Average Exam Score by Parental Involvement")
        comp_table = (
            filtered_df.groupby("Parental_Involvement", as_index=False)
            .agg(
                Student_Count=("Exam_Score", "count"),
                Average_Exam_Score=("Exam_Score", "mean"),
                Average_Study_Hours=("Hours_Studied", "mean"),
                Average_Attendance=("Attendance", "mean")
            )
            .round(2)
        )
        st.dataframe(comp_table, use_container_width=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Student Records as CSV",
            data=csv_bytes,
            file_name="filtered_student_records.csv",
            mime="text/csv"
        )

with tab3:
    st.subheader("Search Student by Student ID")
    s_col1, s_col2 = st.columns([3, 1])
    search_id = s_col1.text_input("Enter Student ID (e.g., STU0001)")
    if s_col2.button("Search Student"):
        if search_id.strip():
            res_df = search_student(search_id)
            if res_df.empty:
                st.warning(f"No record found for Student ID: {search_id}")
            else:
                st.dataframe(res_df, use_container_width=True)
        else:
            st.warning("Please enter a valid Student ID.")

    st.divider()
    op_col1, op_col2, op_col3 = st.columns(3)

    with op_col1:
        st.subheader("Create Student Record")
        with st.form("create_form"):
            new_id = st.text_input("New Student ID (e.g., STU9999)")
            new_gender = st.selectbox("Gender", sorted(df["Gender"].unique().tolist()))
            new_hours = st.number_input("Hours Studied", min_value=0.0, max_value=100.0, value=20.0)
            new_att = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=80.0)
            new_par = st.selectbox("Parental Involvement", sorted(df["Parental_Involvement"].unique().tolist()))
            new_res = st.selectbox("Access to Resources", sorted(df["Access_to_Resources"].unique().tolist()))
            new_mot = st.selectbox("Motivation Level", sorted(df["Motivation_Level"].unique().tolist()))
            new_score = st.number_input("Exam Score", min_value=0.0, max_value=100.0, value=75.0)
            create_btn = st.form_submit_button("Add Record")

            if create_btn:
                if not new_id.strip():
                    st.error("Student ID is required.")
                else:
                    try:
                        insert_student(
                            new_id, new_gender, new_hours, new_att,
                            new_par, new_res, new_mot, new_score
                        )
                        st.success(f"Student {new_id} added successfully.")
                    except sqlite3.IntegrityError:
                        st.error(f"Student ID {new_id} already exists.")

    with op_col2:
        st.subheader("Update Student Record")
        with st.form("update_form"):
            upd_id = st.text_input("Student ID to Update")
            upd_hours = st.number_input("Updated Hours Studied", min_value=0.0, max_value=100.0, value=25.0)
            upd_att = st.number_input("Updated Attendance (%)", min_value=0.0, max_value=100.0, value=85.0)
            upd_par = st.selectbox("Updated Parental Involvement", sorted(df["Parental_Involvement"].unique().tolist()))
            upd_res = st.selectbox("Updated Access to Resources", sorted(df["Access_to_Resources"].unique().tolist()))
            upd_mot = st.selectbox("Updated Motivation Level", sorted(df["Motivation_Level"].unique().tolist()))
            upd_score = st.number_input("Updated Exam Score", min_value=0.0, max_value=100.0, value=82.0)
            update_btn = st.form_submit_button("Update Record")

            if update_btn:
                if not upd_id.strip():
                    st.error("Student ID is required.")
                else:
                    rows_affected = update_student(
                        upd_id, upd_hours, upd_att, upd_par,
                        upd_res, upd_mot, upd_score
                    )
                    if rows_affected > 0:
                        st.success(f"Student {upd_id} updated successfully.")
                    else:
                        st.warning(f"No record found with Student ID {upd_id}.")

    with op_col3:
        st.subheader("Delete Student Record")
        with st.form("delete_form"):
            del_id = st.text_input("Student ID to Delete")
            delete_btn = st.form_submit_button("Delete Record")

            if delete_btn:
                if not del_id.strip():
                    st.error("Student ID is required.")
                else:
                    rows_deleted = delete_student(del_id)
                    if rows_deleted > 0:
                        st.success(f"Student {del_id} deleted successfully.")
                    else:
                        st.warning(f"No record found with Student ID {del_id}.")

        st.subheader("Database Reset")
        if st.button("Reset Database from CSV"):
            init_database(df, force_reset=True)
            st.success("Database reset to original CSV records.")

    st.subheader("Updated Student Records in Database")
    db_records = fetch_all_students()
    st.dataframe(db_records, use_container_width=True)