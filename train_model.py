
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

data = {
    "resume": [
        "python machine learning data science pandas numpy statistics",
        "deep learning machine learning artificial intelligence neural networks",
        "data scientist python sklearn predictive modeling",
        "java selenium manual testing automation testing test cases",
        "software tester bug reporting quality assurance testing",
        "automation testing selenium java testng maven",
        "html css javascript frontend web development",
        "react html css website design responsive web pages",
        "python sql excel data analysis dashboards",
        "data analyst sql power bi excel statistics",
        "python artificial intelligence deep learning neural networks",
        "AI engineer machine learning python NLP computer vision",
        "java software testing selenium automation",
        "python pandas data visualization data analysis",
        "html css web developer frontend javascript",
        "machine learning data science python model training",
        "manual testing test cases bug tracking software quality",
        "sql database reporting excel data analyst",
        "web design HTML CSS JavaScript responsive design",
        "artificial intelligence python neural network deep learning"
    ],
    "role": [
        "Data Scientist",
        "AI Engineer",
        "Data Scientist",
        "Software Tester",
        "Software Tester",
        "Software Tester",
        "Web Developer",
        "Web Developer",
        "Data Analyst",
        "Data Analyst",
        "AI Engineer",
        "AI Engineer",
        "Software Tester",
        "Data Analyst",
        "Web Developer",
        "Data Scientist",
        "Software Tester",
        "Data Analyst",
        "Web Developer",
        "AI Engineer"
    ]
}

df = pd.DataFrame(data)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(df["resume"], df["role"])

joblib.dump(model, "resume_model.pkl")

print("ResumeIQ Model Trained Successfully!")
print("Available Categories:")
print(df["role"].unique())


