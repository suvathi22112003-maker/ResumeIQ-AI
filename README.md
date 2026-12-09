# ResumeIQ – AI Resume Analyzer

## Project Overview
ResumeIQ is an AI-powered resume classification system developed using Python and Machine Learning. It analyzes resume text and predicts the suitable job category based on the skills and keywords provided.

## Features
- Resume text input and analysis
- Automatic resume classification
- Machine Learning-based prediction
- Text preprocessing and feature extraction
- Simple and user-friendly interface

## Technologies Used
- Python
- Machine Learning
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Pandas
- Joblib
- Streamlit

## How It Works
1. The user enters resume text into the application.
2. The system processes the input text.
3. TF-IDF converts the text into numerical features.
4. The trained Logistic Regression model analyzes the features.
5. The application displays the predicted job category.

## Project Structure

- `train_model.py` – Trains the machine learning model.
- `resume_classifier.py` – Runs the resume classification application.
- `resume_model.pkl` – Stores the trained machine learning model.

## Installation

Install the required libraries:

```bash
pip install streamlit pandas scikit-learn joblib
```

## How to Run

```bash
streamlit run resume_classifier.py
```

## Sample Input

```text
Skills: Java, Selenium, Manual Testing,
Automation Testing, Python.

Education: M.Sc Information Technology.

Objective: Seeking an entry-level
Software Testing job.
```

## Expected Output

Predicted Category: Software Testing

*The actual prediction depends on the model's training data.*

## Future Enhancements
- Resume PDF upload
- Skill extraction
- Job role recommendations
- Improved classification accuracy
- Online deployment

## Disclaimer
This project is developed for educational and learning purposes.

## Author
Suvathi

GitHub: [suvathi22112003-maker](https://github.com/suvathi22112003-maker)
