import streamlit as st
import pandas as pd
import joblib
import time

# =============================
# Load Model & Preprocessing
# =============================
model = joblib.load("LR_model.pkl")
preprocess = joblib.load("preprocess.pkl")

# =============================
# Prediction Function
# =============================
def predict(df):
    data_processed = preprocess.transform(df)
    prediction = model.predict(data_processed)
    return prediction[0]

# =============================
# Streamlit App
# =============================
def main():
    st.set_page_config(
        page_title="Student Exam Score Predictor",
        page_icon="🎓",
        layout="centered"
    )

    st.title("🎓 Student Exam Score Prediction")
    st.markdown("### Enter student details to predict exam score")

    with st.form("prediction_form"):
        st.subheader("📋 Student Information")

        Hours_Studied = st.number_input("Hours Studied", 0, 24, 5)
        Attendance = st.slider("Attendance (%)", 0, 100, 75)
        Sleep_Hours = st.number_input("Sleep Hours", 0, 12, 7)
        Previous_Scores = st.slider("Previous Scores", 0, 100, 70)
        Tutoring_Sessions = st.number_input("Tutoring Sessions", 0, 10, 0)
        Physical_Activity = st.slider("Physical Activity (hours/week)", 0, 10, 3)

        Parental_Involvement = st.selectbox("Parental Involvement", ["Low", "Medium", "High"])
        Access_to_Resources = st.selectbox("Access to Resources", ["Low", "Medium", "High"])
        Extracurricular_Activities = st.selectbox("Extracurricular Activities", ["Yes", "No"])
        Motivation_Level = st.selectbox("Motivation Level", ["Low", "Medium", "High"])
        Internet_Access = st.selectbox("Internet Access", ["Yes", "No"])
        Family_Income = st.selectbox("Family Income", ["Low", "Medium", "High"])
        Teacher_Quality = st.selectbox("Teacher Quality", ["Low", "Medium", "High"])
        School_Type = st.selectbox("School Type", ["Public", "Private"])
        Peer_Influence = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"])
        Learning_Disabilities = st.selectbox("Learning Disabilities", ["Yes", "No"])
        Parental_Education_Level = st.selectbox(
            "Parental Education Level",
            ["High School", "College", "Postgraduate"]
        )
        Distance_from_Home = st.selectbox("Distance from Home", ["Near", "Moderate", "Far"])
        Gender = st.selectbox("Gender", ["Male", "Female"])

        submit = st.form_submit_button("🔮 Predict Exam Score")

    if submit:
        input_df = pd.DataFrame({
            "Hours_Studied": [Hours_Studied],
            "Attendance": [Attendance],
            "Parental_Involvement": [Parental_Involvement],
            "Access_to_Resources": [Access_to_Resources],
            "Extracurricular_Activities": [Extracurricular_Activities],
            "Sleep_Hours": [Sleep_Hours],
            "Previous_Scores": [Previous_Scores],
            "Motivation_Level": [Motivation_Level],
            "Internet_Access": [Internet_Access],
            "Tutoring_Sessions": [Tutoring_Sessions],
            "Family_Income": [Family_Income],
            "Teacher_Quality": [Teacher_Quality],
            "School_Type": [School_Type],
            "Peer_Influence": [Peer_Influence],
            "Physical_Activity": [Physical_Activity],
            "Learning_Disabilities": [Learning_Disabilities],
            "Parental_Education_Level": [Parental_Education_Level],
            "Distance_from_Home": [Distance_from_Home],
            "Gender": [Gender],
        })

        with st.spinner("Predicting exam score..."):
            time.sleep(1)
            result = predict(input_df)

        st.success("✅ Prediction Successful")
        st.metric("📊 Predicted Exam Score", f"{result:.2f}")

if __name__ == "__main__":
    main()
