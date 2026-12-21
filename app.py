
import streamlit as st
import pandas as pd
import sqlite3
import joblib
import json
import os
import plotly.express as px

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Smart Civic Intelligence",
    page_icon="🏙️",
    layout="wide"
)

st.title("🏙️ Smart Civic Complaint Intelligence")
st.caption(
    "AI-powered complaint classification and "
    "civic issue management platform"
)

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "models/civic_model.pkl"
    )

    with open("models/metadata.json", "r") as f:
        metadata = json.load(f)

    return model, metadata


if not os.path.exists("models/civic_model.pkl"):
    st.error("Model not found. Run train_model.py first.")
    st.stop()

model, metadata = load_model()

agency_mapping = metadata["agency_mapping"]

# =====================================
# 3. DATABASE CONNECTION
# =====================================

os.makedirs("database", exist_ok=True)

DB_PATH = "database/complaints.db"


def get_connection():

    return sqlite3.connect(DB_PATH)


def initialize_database():

    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS complaints (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            complaint_ref TEXT,

            description TEXT,

            category TEXT,

            department TEXT,

            priority TEXT,

            confidence REAL,

            location TEXT,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        )
    """)

    conn.commit()
    conn.close()


initialize_database()


# =====================================
# 4. PRIORITY CLASSIFICATION RULES
# =====================================

def determine_priority(description):

    text = description.lower()

    critical_words = [
        "fire",
        "electrocution",
        "exposed electric wire",
        "gas leak",
        "collapse",
        "major flooding"
    ]

    high_words = [
        "accident",
        "dangerous pothole",
        "overflowing sewage",
        "open manhole",
        "fallen tree",
        "contaminated water"
    ]

    if any(word in text for word in critical_words):
        return "Critical"

    elif any(word in text for word in high_words):
        return "High"

    else:
        return "Normal"


# =====================================
# 5. SAVE COMPLAINT
# =====================================

def save_complaint(
    description,
    category,
    department,
    priority,
    confidence,
    location
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO complaints (
            description,
            category,
            department,
            priority,
            confidence,
            location
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        description,
        category,
        department,
        priority,
        confidence,
        location
    ))

    record_id = cursor.lastrowid

    complaint_ref = f"CIV-{record_id:06d}"

    cursor.execute("""
        UPDATE complaints
        SET complaint_ref = ?
        WHERE id = ?
    """, (complaint_ref, record_id))

    conn.commit()
    conn.close()

    return complaint_ref


# =====================================
# 6. NAVIGATION
# =====================================

citizen_tab, admin_tab = st.tabs([
    "👤 Citizen Portal",
    "📊 Admin Dashboard"
])


# =====================================
# 7. CITIZEN PORTAL
# =====================================

with citizen_tab:

    st.header("Submit a Civic Complaint")

    st.write(
        "Describe your civic issue below. "
        "Our ML model will classify the complaint."
    )

    with st.form("complaint_form"):

        description = st.text_area(
            "Complaint Description",
            placeholder=(
                "Example: There is a pothole "
                "near the main road..."
            ),
            height=130
        )

        location = st.text_input(
            "Location",
            placeholder="Enter area or street name"
        )

        submitted = st.form_submit_button(
            "Analyze and Submit Complaint",
            use_container_width=True
        )

    if submitted:

        if len(description.strip()) < 5:

            st.error(
                "Please enter a meaningful complaint."
            )

        else:

            # ML prediction
            category = model.predict(
                [description]
            )[0]

            probabilities = model.predict_proba(
                [description]
            )[0]

            confidence = float(
                max(probabilities)
            )

            # Department mapping
            department = agency_mapping.get(
                category,
                "Department not identified"
            )

            # Rule-based priority
            priority = determine_priority(
                description
            )

            # Save complaint
            complaint_ref = save_complaint(
                description,
                category,
                department,
                priority,
                confidence,
                location
            )

            st.divider()

            st.subheader("Prediction Results")

            c1, c2 = st.columns(2)

            with c1:

                st.metric(
                    "Predicted Category",
                    category
                )

                st.metric(
                    "Responsible Department",
                    department
                )

            with c2:

                st.metric(
                    "Model Confidence",
                    f"{confidence:.1%}"
                )

                st.metric(
                    "Complaint Priority",
                    priority
                )

            if confidence < 0.35:

                st.warning(
                    "The model is uncertain about this "
                    "complaint. Manual verification is recommended."
                )

            st.success(
                f"Complaint submitted successfully! "
                f"Reference ID: {complaint_ref}"
            )

            st.info(
                "This is a demonstration system. "
                "The department assignment is a prediction, "
                "not an official government registration."
            )


# =====================================
# 8. ADMIN DASHBOARD
# =====================================

with admin_tab:

    st.header("Civic Administration Dashboard")

    conn = get_connection()

    data = pd.read_sql_query(
        "SELECT * FROM complaints",
        conn
    )

    conn.close()

    if data.empty:

        st.info(
            "No complaints have been submitted yet. "
            "Submit a complaint through the Citizen Portal."
        )

    else:

        # KPI CARDS

        total = len(data)

        critical = len(
            data[data["priority"] == "Critical"]
        )

        high = len(
            data[data["priority"] == "High"]
        )

        departments = data["department"].nunique()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Complaints", total)
        c2.metric("Critical Complaints", critical)
        c3.metric("High Priority", high)
        c4.metric("Departments", departments)

        st.divider()

        # CATEGORY CHART

        st.subheader("Complaint Category Distribution")

        category_counts = (
            data["category"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category", "Count"
        ]

        fig1 = px.bar(
            category_counts,
            x="Category",
            y="Count",
            color="Count",
            title="Complaints by Category"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

        # DEPARTMENT CHART

        st.subheader("Department-wise Complaints")

        department_counts = (
            data["department"]
            .value_counts()
            .reset_index()
        )

        department_counts.columns = [
            "Department", "Count"
        ]

        fig2 = px.pie(
            department_counts,
            names="Department",
            values="Count",
            title="Department Distribution"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        # PRIORITY CHART

        st.subheader("Priority Distribution")

        priority_counts = (
            data["priority"]
            .value_counts()
            .reset_index()
        )

        priority_counts.columns = [
            "Priority", "Count"
        ]

        fig3 = px.bar(
            priority_counts,
            x="Priority",
            y="Count",
            color="Priority",
            title="Complaint Priority Analysis"
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

        # COMPLAINT TABLE

        st.subheader("Complaint Records")

        st.dataframe(
            data[
                [
                    "complaint_ref",
                    "description",
                    "category",
                    "department",
                    "priority",
                    "location",
                    "created_at"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        # DOWNLOAD REPORT

        csv = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Complaint Report",
            data=csv,
            file_name="civic_complaints_report.csv",
            mime="text/csv"
        )


# =====================================
# 9. FOOTER
# =====================================

st.divider()

st.caption(
    "Smart Civic Complaint Intelligence System | "
    "Academic Machine Learning Project"
)
