import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

plt.style.use("fivethirtyeight")

st.sidebar.markdown("# Logistic Regression Classifier")

dataset = st.sidebar.selectbox("Select Dataset", ("Binary", "Multiclass"))
penalty = st.sidebar.selectbox("Regularization", ("l2", "l1", "elasticnet", "none"))
c_input = float(st.sidebar.number_input("C", value=1.0))
solver = st.sidebar.selectbox("Solver", ("newton-cg", "lbfgs", "liblinear", "sag", "saga"))
max_iter = int(st.sidebar.number_input("Max Iterations", value=100))
l1_ratio = st.sidebar.number_input("l1 Ratio", min_value=0.0, max_value=1.0, value=0.5, step=0.01, format="%.2f")

fig, ax = plt.subplots()

if dataset == "Binary":
    X, y = make_blobs(n_features=2, centers=2, random_state=6)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="rainbow")
elif dataset == "Multiclass":
    X, y = make_blobs(n_features=2, centers=3, random_state=2)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="rainbow")

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
orig = st.pyplot(fig)

if st.sidebar.button("Run Algorithm"):
    orig.empty()

    clf = LogisticRegression(
        penalty=penalty,
        C=c_input,
        solver=solver,
        max_iter=max_iter,
        l1_ratio=l1_ratio if penalty in ("l1", "elasticnet") and solver == "saga" else None,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    a = np.arange(start=X[:, 0].min() - 1, stop=X[:, 0].max() + 1, step=0.01)
    b = np.arange(start=X[:, 1].min() - 1, stop=X[:, 1].max() + 1, step=0.01)
    XX, YY = np.meshgrid(a, b)
    input_array = np.array([XX.ravel(), YY.ravel()]).T
    labels = clf.predict(input_array)

    ax.contourf(XX, YY, labels.reshape(XX.shape), alpha=0.5, cmap="rainbow")
    ax.set_xlabel("Col1")
    ax.set_ylabel("Col2")

    st.pyplot(fig)
    st.subheader(f"Accuracy: {round(acc, 2)}")
