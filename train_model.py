

import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

data = {
    "resume": [
        "python machine learning data science",
        "java selenium software testing",
        "python sql data analysis",
        "html css web development",
        "manual testing automation testing",
        "python deep learning artificial intelligence",
        "sql excel data analyst",
        "java selenium automation"
    ],
    "role": [
        "Data Scientist",
        "Software Tester",
        "Data Analyst",
        "Web Developer",
        "Software Tester",
        "AI Engineer",
        "Data Analyst",
        "Software Tester"
    ]
}

df = pd.DataFrame(data)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

model.fit(df["resume"], df["role"])

joblib.dump(model, "resume_model.pkl")

print("Model trained successfully!")
