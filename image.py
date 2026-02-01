import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Image Classification", layout="centered")

st.title("🧠 Image Classification (Python 3.14 Compatible)")
st.write("⚠️ No TensorFlow / No PyTorch – NumPy + Scikit-Learn only")

# --------------------------------------------------
# LOAD DATASET (MNIST)
# --------------------------------------------------
@st.cache_data
def load_data():
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data
    y = mnist.target.astype(int)

    X = X / 255.0  # normalize

    return train_test_split(X, y, test_size=0.2, random_state=42)

X_train, X_test, y_train, y_test = load_data()

# Keep copy for visualization
X_test_images = X_test.copy()

# --------------------------------------------------
# FEATURE SCALING
# --------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------
st.subheader("⚙️ Model Training")

if st.button("🚀 Train Image Classifier"):
    with st.spinner("Training model..."):
        model = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        st.session_state["model"] = model

    st.success("✅ Model trained successfully!")

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------
if "model" in st.session_state:
    model = st.session_state["model"]

    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    st.subheader("📊 Model Accuracy")
    st.write(f"**Accuracy:** {acc * 100:.2f}%")

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------
    st.subheader("📌 Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    st.pyplot(fig)

# --------------------------------------------------
# SAMPLE PREDICTIONS
# --------------------------------------------------
st.subheader("🖼️ Sample Predictions")

if st.checkbox("Show sample test images"):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        img = X_test_images[i].reshape(28, 28)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Label: {y_test[i]}")
        ax.axis("off")

    st.pyplot(fig)
