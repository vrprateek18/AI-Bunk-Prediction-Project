
import os
import pandas as pd
import numpy as np
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# --------------------------------------------------
# Global config: robust data path
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "bunk_timetable_dataset.csv")


# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def normalize_yes_no(x: str) -> str:
    """Convert various yes/no styles into clean 'Yes' or 'No'."""
    x = str(x).strip().lower()
    if x in ["yes", "y", "1", "true", "yes "]:
        return "Yes"
    else:
        return "No"


def load_and_prepare_data(path: str):
    """Load the messy CSV and perform all preprocessing in one place."""
    df_raw = pd.read_csv(path)
    df = df_raw.copy()

    # Replace empty strings with NaN so they can be treated as missing
    df = df.replace("", np.nan)

    # Fill missing categorical values with mode
    cat_cols_with_na = ["Day", "Time_Slot", "Subject", "Teacher", "Event_Day", "Test_Day"]
    for col in cat_cols_with_na:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Fill numeric attendance with median
    df["Previous_Attendance_Percentage"] = df["Previous_Attendance_Percentage"].fillna(
        df["Previous_Attendance_Percentage"].median()
    )

    # -------- Normalise Day names --------
    df["Day"] = df["Day"].astype(str).str.strip().str.lower()
    day_map = {
        "mon": "Monday", "monday": "Monday", "mon ": "Monday",
        "tue": "Tuesday", "tuesday": "Tuesday", "tue ": "Tuesday",
        "wed": "Wednesday", "wednesday": "Wednesday", "wed ": "Wednesday",
        "thu": "Thursday", "thurs": "Thursday", "thursday": "Thursday", "thu ": "Thursday",
        "fri": "Friday", "friday": "Friday", "fri ": "Friday",
        "sat": "Saturday", "saturday": "Saturday", "sat ": "Saturday",
    }
    df["Day"] = df["Day"].map(day_map).fillna("Other")

    # -------- Normalise Subject names --------
    df["Subject"] = df["Subject"].astype(str).str.strip().str.lower()
    subject_map = {
        "physics": "Physics", "phy": "Physics", "phy ": "Physics",
        "physics lab": "Physics Lab", "phy lab": "Physics Lab", "phy lab ": "Physics Lab",
        "basic arch of mac os x": "Basic Architecture of Mac OS X",
        "mac os x arch": "Basic Architecture of Mac OS X",
        "mac architecture": "Basic Architecture of Mac OS X",
        "mac os x": "Basic Architecture of Mac OS X",
        "mac os x lab": "Mac OS X Lab", "mac lab": "Mac OS X Lab",
        "mac osx lab": "Mac OS X Lab", "mac lab ": "Mac OS X Lab",
        "intro to ai & ml": "Introduction to AI & ML",
        "introduction to ai and ml": "Introduction to AI & ML",
        "ai & ml": "Introduction to AI & ML", "ai-ml": "Introduction to AI & ML",
        "mathematics i": "Mathematics I", "maths 1": "Mathematics I",
        "maths-i": "Mathematics I",
        "programming in c": "Programming in C", "prog in c": "Programming in C",
        "c programming": "Programming in C", "c-programming": "Programming in C",
        "c programming lab": "C Programming Lab", "c lab": "C Programming Lab",
        "c prog lab": "C Programming Lab", "c lab ": "C Programming Lab",
        "intro to data science": "Introduction to Data Science",
        "introduction to ds": "Introduction to Data Science",
        "data science intro": "Introduction to Data Science", "intro ds": "Introduction to Data Science",
        "comm skills for engineers": "Communication Skills for Engineers",
        "communication skills": "Communication Skills for Engineers",
        "comm skills": "Communication Skills for Engineers", "cse comm skills": "Communication Skills for Engineers",
        "linux lab": "Linux Lab", "linux practical": "Linux Lab", "linux lab ": "Linux Lab",
    }
    df["Subject"] = df["Subject"].map(subject_map).fillna("Other")

    # -------- Normalise Teacher IDs --------
    df["Teacher"] = df["Teacher"].astype(str).str.strip().str.lower()
    teacher_map = {
        "t1": "Teacher_1", "t_1": "Teacher_1", "teacher 1": "Teacher_1", "teacher-1": "Teacher_1",
        "t2": "Teacher_2", "t_2": "Teacher_2", "teacher 2": "Teacher_2", "teacher-2": "Teacher_2",
        "t3": "Teacher_3", "t_3": "Teacher_3", "teacher 3": "Teacher_3", "teacher-3": "Teacher_3",
        "t4": "Teacher_4", "t_4": "Teacher_4", "teacher 4": "Teacher_4", "teacher-4": "Teacher_4",
        "t5": "Teacher_5", "t_5": "Teacher_5", "teacher 5": "Teacher_5", "teacher-5": "Teacher_5",
        "t6": "Teacher_6", "t_6": "Teacher_6", "teacher 6": "Teacher_6", "teacher-6": "Teacher_6",
    }
    df["Teacher"] = df["Teacher"].map(teacher_map).fillna("Teacher_Unknown")

    # -------- Normalise Yes/No columns --------
    df["Event_Day"] = df["Event_Day"].apply(normalize_yes_no)
    df["Test_Day"] = df["Test_Day"].apply(normalize_yes_no)
    df["Bunked"] = df["Bunked"].apply(normalize_yes_no)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Clip extreme attendance values to a realistic range
    df["Previous_Attendance_Percentage"] = df["Previous_Attendance_Percentage"].clip(lower=40, upper=100)

    return df


def train_model(df):
    """Build the preprocessing + Decision Tree model pipeline and train it."""
    X = df.drop(["Bunked", "Record_ID"], axis=1)
    y = df["Bunked"]

    categorical_cols = [
        "Day", "Time_Slot", "Subject", "Session_Type",
        "Interest_Level", "Teacher", "Event_Day", "Test_Day"
    ]
    numeric_cols = ["Week", "Period", "Previous_Attendance_Percentage"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=6, random_state=42)

    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return clf, acc, X


# Subject meta for UI (session type + interest level)
SUBJECT_META = {
    "Physics": ("Lecture", "Medium"),
    "Physics Lab": ("Lab", "High"),
    "Basic Architecture of Mac OS X": ("Lecture", "High"),
    "Mac OS X Lab": ("Lab", "High"),
    "Introduction to AI & ML": ("Lecture", "High"),
    "Mathematics I": ("Lecture", "Low"),
    "Programming in C": ("Lecture", "Medium"),
    "C Programming Lab": ("Lab", "High"),
    "Introduction to Data Science": ("Lecture", "High"),
    "Communication Skills for Engineers": ("Lecture", "High"),
    "Linux Lab": ("Lab", "Medium"),
}

TIME_SLOTS_CANON = {
    1: "09:00-09:55",
    2: "09:55-10:50",
    3: "10:50-11:45",
    4: "11:45-12:40",
    5: "12:40-13:35",
    6: "13:35-14:30",
    7: "14:30-15:25",
    8: "15:25-16:20",
    9: "16:20-17:15",
}


def main():
    st.title("🎓 AI-Based Bunk Prediction & Attendance Insight System")
    st.write(
        """
        This app uses a trained Machine Learning model to predict whether a given class
        is likely to be **bunked** or **attended**, using a timetable-based dataset.
        """
    )

    # Load and prepare data, then train model
    df = load_and_prepare_data(DATA_PATH)
    clf, acc, X = train_model(df)

    # ---------------- Sidebar inputs ----------------
    st.sidebar.header("Class Details (Input)")

    week = st.sidebar.number_input("Week", min_value=1, max_value=8, value=1, step=1)
    day = st.sidebar.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"])
    period = st.sidebar.selectbox("Period", list(range(1, 10)))
    time_slot = TIME_SLOTS_CANON[period]

    subject = st.sidebar.selectbox("Subject", list(SUBJECT_META.keys()))
    session_type, interest_level = SUBJECT_META[subject]

    teacher = st.sidebar.selectbox(
        "Teacher (ID)",
        ["Teacher_1", "Teacher_2", "Teacher_3", "Teacher_4", "Teacher_5", "Teacher_6"],
    )
    event_day = st.sidebar.selectbox("Event Day?", ["No", "Yes"])
    test_day = st.sidebar.selectbox("Test Day?", ["No", "Yes"])
    prev_att = st.sidebar.slider("Previous Attendance (%)", min_value=40, max_value=100, value=75, step=1)

    # ---------------- Prediction section ----------------
    if st.button("Predict Bunk"):
        sample = pd.DataFrame([
            {
                "Week": week,
                "Day": day,
                "Period": period,
                "Time_Slot": time_slot,
                "Subject": subject,
                "Session_Type": session_type,
                "Interest_Level": interest_level,
                "Teacher": teacher,
                "Event_Day": event_day,
                "Test_Day": test_day,
                "Previous_Attendance_Percentage": prev_att,
            }
        ])

        pred = clf.predict(sample)[0]
        proba = clf.predict_proba(sample)[0]
        yes_idx = list(clf.classes_).index("Yes")
        bunk_prob = proba[yes_idx]

        st.subheader("Prediction")
        if pred == "Yes":
            st.error(
                f"⚠️ This class is likely to be **BUNKED**.\n\n"
                f"Estimated bunk probability: **{bunk_prob*100:.1f}%**"
            )
        else:
            st.success(
                f"✅ This class is likely to be **ATTENDED**.\n\n"
                f"Estimated bunk probability: **{bunk_prob*100:.1f}%**"
            )

        st.caption(f"Model validation accuracy on test data: **{acc*100:.1f}%**")

    # ---------------- Extra insights ----------------
    st.markdown("---")
    st.subheader("Dataset sample (features used for training)")
    st.dataframe(X.head())

    st.subheader("Bunk rate by subject (from dataset)")
    bunk_rate_by_subject = (
        df.groupby("Subject")["Bunked"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )
    st.bar_chart(bunk_rate_by_subject)


if __name__ == "__main__":
    main()
