import streamlit as st
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page Config
st.set_page_config(
    page_title="AI Classification System",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 AI Flower Classification System")
st.write("Predict Iris Flower Species using Machine Learning")

# Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model Training
model = RandomForestClassifier()

model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

st.success(
    f"Model Accuracy: {accuracy*100:.2f}%"
)

st.subheader("Enter Flower Details")

sepal_length = st.slider(
    "Sepal Length",
    4.0,
    8.0,
    5.1
)

sepal_width = st.slider(
    "Sepal Width",
    2.0,
    5.0,
    3.5
)

petal_length = st.slider(
    "Petal Length",
    1.0,
    7.0,
    1.4
)

petal_width = st.slider(
    "Petal Width",
    0.1,
    3.0,
    0.2
)

if st.button("Predict Flower"):

    prediction = model.predict([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    flower = iris.target_names[
        prediction[0]
    ]

    st.balloons()

    st.info(
        f"Predicted Flower: {flower.upper()}"
    )

st.markdown("---")

st.caption(
    "Developed by Keshav Kumar "
)