import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analysis",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .hero {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        padding: 1.5rem 2rem; border-radius: 14px; color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; font-size: 2rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    </style>
    <div class="hero">
        <h1>🎓 Student Performance Analysis</h1>
        <p>PFAI Minor Assignment · Data analysis, visualization and ML data preparation</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    data = {
        "Student_ID": range(1, 16),
        "Student_Name": [
            "Ali", "Sara", "Ahmed", "Ayesha", "Usman",
            "Fatima", "Hassan", "Zainab", "Bilal", "Maryam",
            "Hamza", "Noor", "Umar", "Hira", "Danish",
        ],
        "Attendance": [90, 85, 70, 95, 60, 80, 75, 92, 65, 88, 72, 98, 55, 83, 78],
        "Study_Hours": [4, 5, 2, 6, 1, 4, 3, 5, 2, 4, 3, 6, 1, 4, 3],
        "Assignment_Marks": [85, 90, 55, 95, 40, 80, 70, 92, 50, 88, 65, 98, 35, 82, 75],
        "Quiz_Marks": [80, 88, 50, 92, 35, 78, 68, 90, 45, 85, 60, 96, 30, 80, 70],
        "Final_Marks": [85, 90, 55, 95, 40, 80, 70, 92, 50, 88, 65, 98, 35, 82, 75],
    }
    return pd.DataFrame(data)


df = load_data()

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
st.sidebar.header("⚙️ Settings")
pass_mark = st.sidebar.slider("Pass mark (Final Marks)", 30, 90, 60)
att_limit = st.sidebar.slider("Low attendance limit (%)", 50, 90, 75)
test_size = st.sidebar.slider("Test size", 0.10, 0.50, 0.25, step=0.05)
random_state = st.sidebar.number_input("Random state", 0, 999, 42)
bins = st.sidebar.slider("Histogram bins", 3, 10, 5)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Dataset", "📊 Visualizations", "🔍 Interpretation", "🧮 ML Preparation", "✂️ Train/Test Split"]
)

# ------------------------------------------------------------------
# Part 1: Dataset and basic analysis
# ------------------------------------------------------------------
with tab1:
    st.subheader("Complete Student Dataset")
    st.dataframe(df, width="stretch", hide_index=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average Marks", f"{df['Final_Marks'].mean():.2f}")
    c2.metric("Highest Marks", int(df["Final_Marks"].max()))
    c3.metric("Lowest Marks", int(df["Final_Marks"].min()))
    c4.metric("Dataset Shape", f"{df.shape[0]} × {df.shape[1]}")

    st.subheader("First Five Records")
    st.dataframe(df.head(), width="stretch", hide_index=True)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**Column Names**")
        st.write(df.columns.tolist())
    with col_b:
        st.markdown("**Data Types**")
        st.dataframe(df.dtypes.astype(str).rename("dtype"))
    with col_c:
        st.markdown("**Missing Values**")
        st.dataframe(df.isnull().sum().rename("missing"))

# ------------------------------------------------------------------
# Part 2: Visualizations
# ------------------------------------------------------------------
with tab2:
    st.subheader("Student Performance Charts")

    left, right = st.columns(2)

    with left:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(df["Student_Name"], df["Final_Marks"], color="green",
                marker="o", linestyle="--", label="Final Marks")
        ax.set_title("Students Final Marks - Line Chart")
        ax.set_xlabel("Student Names")
        ax.set_ylabel("Final Marks")
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig)

    with right:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(df["Student_Name"], df["Final_Marks"], color="skyblue", width=0.6)
        for i, marks in enumerate(df["Final_Marks"]):
            ax.text(i, marks + 1, str(marks), ha="center", fontsize=8)
        ax.set_title("Students Final Marks - Bar Chart")
        ax.set_xlabel("Student Names")
        ax.set_ylabel("Final Marks")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y")
        fig.tight_layout()
        st.pyplot(fig)

    left, right = st.columns(2)

    with left:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(df["Student_Name"], df["Attendance"], color="orange")
        ax.set_title("Students Attendance Percentage")
        ax.set_xlabel("Attendance Percentage")
        ax.set_ylabel("Student Names")
        ax.grid(axis="x")
        fig.tight_layout()
        st.pyplot(fig)

    with right:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df["Study_Hours"], df["Final_Marks"], color="red", s=100)
        ax.set_title("Study Hours vs Final Marks")
        ax.set_xlabel("Daily Study Hours")
        ax.set_ylabel("Final Marks")
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df["Final_Marks"], bins=bins, color="purple", edgecolor="black")
    ax.set_title("Distribution of Students Final Marks")
    ax.set_xlabel("Final Marks")
    ax.set_ylabel("Number of Students")
    ax.grid(axis="y")
    fig.tight_layout()
    st.pyplot(fig)

# ------------------------------------------------------------------
# Part 3: Interpretation
# ------------------------------------------------------------------
with tab3:
    st.subheader("Data Interpretation")

    best = df.loc[df["Final_Marks"].idxmax()]
    worst = df.loc[df["Final_Marks"].idxmin()]

    c1, c2 = st.columns(2)
    c1.success(f"🏆 Highest: **{best['Student_Name']}** with {best['Final_Marks']} marks")
    c2.error(f"📉 Lowest: **{worst['Student_Name']}** with {worst['Final_Marks']} marks")

    st.markdown(f"#### Students with attendance below {att_limit}%")
    low_att = df[df["Attendance"] < att_limit]
    st.dataframe(low_att[["Student_Name", "Attendance"]],
                 width="stretch", hide_index=True)

    st.markdown("#### Study Hours vs Final Marks")
    corr = df["Study_Hours"].corr(df["Final_Marks"])
    st.metric("Correlation", f"{corr:.4f}")
    if corr > 0:
        st.info("There is a positive relationship between study hours and final marks.")
    elif corr < 0:
        st.info("There is a negative relationship between study hours and final marks.")
    else:
        st.info("There is no linear relationship.")

    st.markdown("#### Histogram Analysis")
    counts, edges = np.histogram(df["Final_Marks"], bins=bins)
    top = counts.argmax()
    st.write(
        f"Most students scored between **{edges[top]:.1f}** and "
        f"**{edges[top + 1]:.1f}** marks ({counts[top]} students)."
    )

    st.markdown("#### Overall Observations")
    st.markdown(
        f"""
1. {best['Student_Name']} achieved the highest marks ({best['Final_Marks']}).
2. {worst['Student_Name']} achieved the lowest marks ({worst['Final_Marks']}).
3. {len(low_att)} students have attendance below {att_limit}%.
4. Students with more study hours generally achieved higher marks.
5. The highest number of students scored in the {edges[top]:.0f}-{edges[top + 1]:.0f} marks range.
"""
    )

# ------------------------------------------------------------------
# Part 4: ML preparation
# ------------------------------------------------------------------
ml_df = df.copy()
ml_df["Pass"] = (ml_df["Final_Marks"] >= pass_mark).astype(int)
feature_cols = ["Attendance", "Study_Hours", "Assignment_Marks", "Quiz_Marks"]
X = ml_df[feature_cols]
y = ml_df["Pass"]

with tab4:
    st.subheader("Preparing Dataset for Machine Learning")
    st.markdown(f"A **Pass** column is created: `1` if Final Marks ≥ {pass_mark}, otherwise `0`.")

    st.dataframe(ml_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Input Features (X)**")
        st.dataframe(X, width="stretch", hide_index=True)
        st.caption(f"Shape of X: {X.shape}")
    with c2:
        st.markdown("**Target Variable (y)**")
        st.dataframe(y, width="stretch")
        st.caption(f"Shape of y: {y.shape}")

    st.bar_chart(y.value_counts().rename(index={1: "Pass", 0: "Fail"}))

# ------------------------------------------------------------------
# Part 5: Train/test split
# ------------------------------------------------------------------
with tab5:
    st.subheader("Training and Testing Data Preparation")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state)
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("X_train records", len(X_train))
    c2.metric("X_test records", len(X_test))
    c3.metric("y_train records", len(y_train))
    c4.metric("y_test records", len(y_test))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**X_train**")
        st.dataframe(X_train, width="stretch")
        st.markdown("**y_train**")
        st.dataframe(y_train, width="stretch")
    with c2:
        st.markdown("**X_test**")
        st.dataframe(X_test, width="stretch")
        st.markdown("**y_test**")
        st.dataframe(y_test, width="stretch")

    st.markdown("#### Verification")
    st.write("X_train and y_train rows match:", len(X_train) == len(y_train))
    st.write("X_test and y_test rows match:", len(X_test) == len(y_test))

st.caption("Built with Streamlit · pandas · matplotlib · scikit-learn")
