# Sonar Rock vs Mine Detection System

This is a Machine Learning project that detects whether an underwater object is a Rock or a Mine using SONAR signal data.

I built this project while learning Machine Learning and Streamlit.

---

## Project Overview

SONAR is used to detect objects underwater using sound waves.  
This project uses a Logistic Regression model trained on sonar data.

The model predicts:

- Rock
- Mine

---

## How it works

1. User enters 60 sonar signal values  
2. Data is processed using NumPy  
3. Machine Learning model predicts the result  
4. Result is shown using Streamlit web app  

---

## Tech Stack

- Python  
- Streamlit  
- NumPy  
- Scikit-learn  
- Machine Learning  

---

## Project Structure

sonardetection_website/
│
├── main.py
├── sonar_model.sav
├── requirements.txt

---

## How to run

Install dependencies:

pip install -r requirements.txt

Run the app:

streamlit run main.py

---

## Model Details

Algorithm: Logistic Regression  
Dataset: SONAR dataset  
Features: 60  
Accuracy: 83%

---

## Developer

Abhishek Kushwaha  
Python and Machine Learning learner  

---

## Future Improvements

- Better UI design  
- CSV upload improvement  
- Accuracy improvement  
- Online deployment  

---

## Note

This project is part of my learning journey in Machine Learning and Streamlit.
