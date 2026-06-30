import streamlit as st
import pandas as pd
import joblib

model = joblib.load('model.pkl')
encoder = joblib.load('encoder.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

st.set_page_config(page_title="Placement Predictor", page_icon="🎓")
st.title("🎓 Student Placement Predictor")
st.write("Apni details daalo aur dekho placement chances kya hain")

study_hours = st.number_input("Study Hours (per day)", min_value=1, max_value=11, value=5)
attendance = st.number_input("Attendance (%)", min_value=40.0, max_value=100.0, value=75.0)
sleep_hours = st.number_input("Sleep Hours", min_value=4.0, max_value=9.0, value=7.0)
internet_usage = st.number_input("Internet Usage (hours)", min_value=1, max_value=11, value=4)
assignment_marks = st.number_input("Assignment Marks", min_value=0.0, max_value=20.0, value=15.0)
previous_score = st.number_input("Previous Score", min_value=35.0, max_value=95.0, value=65.0)
exam_score = st.number_input("Exam Score", min_value=26.67, max_value=100.0, value=60.0)

if st.button("Predict Placement Status"):
    input_dict = {
        'study_hours': study_hours,
        'attendance': attendance,
        'sleep_hours': sleep_hours,
        'internet_usage': internet_usage,
        'assignments_completed': assignment_marks, 
        'previous_score': previous_score,
        'exam_score': exam_score
    }
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[columns] 

    # Scale
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0]


    predicted_label = encoder.inverse_transform([prediction])[0]

    st.subheader("Result")
    if predicted_label == 1 or str(predicted_label).lower() == 'placed':
        st.success(f"Prediction: Placed ✅")
    else:
        st.error(f"Prediction: {predicted_label} ❌")

    st.write(f"Confidence: {max(probability) * 100:.2f}%")