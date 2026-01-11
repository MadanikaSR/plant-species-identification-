import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Leaf Classification Decision Tree vs KNN", layout="wide")

st.title("Identification of Plant Species using Leaf Dataset")
st.write("**This app demonstrates automated plant species classification using numerical features with PATE.**")

uploaded_file = st.file_uploader("Upload your dataset file (CSV)", type=["csv"])
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    columns = [
        "Class (Species)", "Specimen Number", "Eccentricity", "Aspect Ratio", "Elongation",
        "Solidity", "Stochastic Convexity", "Isoperimetric Factor", "Maximal Indentation Depth",
        "Lobedness", "Average Intensity", "Average Contrast", "Smoothness",
        "Third Moment", "Uniformity", "Entropy"
    ]
    data.columns = columns
    st.dataframe(data.head())

    features = data.columns[2:]

    def plot_hist_kde(df, features, title, color):
        n_features = len(features)
        n_cols = 4
        n_rows = math.ceil(n_features / n_cols)
        fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(18, 12))
        axes = axes.flatten()
        for i, col in enumerate(features):
            sns.histplot(df[col], bins=30, kde=True, color=color, ax=axes[i])
            axes[i].set_title(col, fontsize=10)
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        fig.suptitle(title, fontsize=16, y=1.02)
        plt.tight_layout()
        return fig

    def plot_boxplots(df, features, title, palette):
        fig, ax = plt.subplots(figsize=(14,6))
        sns.boxplot(data=df[features], orient='h', palette=palette, ax=ax)
        ax.set_title(title, fontsize=16)
        plt.tight_layout()
        return fig

    st.header("Original Data Visualization")
    st.pyplot(plot_hist_kde(data, features, "Original Feature Distributions", "steelblue"))
    st.pyplot(plot_boxplots(data, features, "Original Feature Boxplots", "coolwarm"))

    skew_before = data[features].skew()
    skewed_features = skew_before[abs(skew_before) > 0.5].index.tolist()
    qt = QuantileTransformer(output_distribution='normal', random_state=42)
    data_normalized = data.copy()
    data_normalized[skewed_features] = qt.fit_transform(data[skewed_features])

    st.header("Normalized Data Visualization")
    st.pyplot(plot_hist_kde(data_normalized, features, "Normalized Feature Distributions", "seagreen"))
    st.pyplot(plot_boxplots(data_normalized, features, "Normalized Feature Boxplots", "Greens"))

    X = data_normalized.iloc[:, 2:].values
    y = data_normalized.iloc[:, 0].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    st.header("PATE Differential PRivacy")

    n_teachers = 10
    rng = np.random.default_rng(42)
    n_samples_train = X_train.shape[0]
    shuffled_idx = rng.permutation(n_samples_train)
    teacher_parts = np.array_split(shuffled_idx, n_teachers)

    teacher_models = []
    unique_classes = np.unique(y_train)
    n_classes = len(unique_classes)
    class_to_idx = {c: i for i, c in enumerate(unique_classes)}

    for i, part in enumerate(teacher_parts):
        model = DecisionTreeClassifier(max_depth=8, random_state=42 + i)
        model.fit(X_train[part], y_train[part])
        teacher_models.append(model)

    X_public, _, y_public_true, _ = train_test_split(X_train, y_train, test_size=0.8, random_state=42)

    teacher_votes = np.zeros((X_public.shape[0], n_classes))
    for model in teacher_models:
        preds = model.predict(X_public)
        for j, p in enumerate(preds):
            teacher_votes[j, class_to_idx[p]] += 1

    epsilons = [0.1, 0.3, 0.5, 1.0, 2.0]
    pate_results = []
    for eps in epsilons:
        scale = 1 / eps
        noisy_votes = teacher_votes + rng.laplace(0, scale, teacher_votes.shape)
        noisy_labels = unique_classes[np.argmax(noisy_votes, axis=1)]
        student = DecisionTreeClassifier(max_depth=8, random_state=999)
        student.fit(X_public, noisy_labels)
        preds = student.predict(X_test)
        acc = accuracy_score(y_test, preds)
        pate_results.append([eps, acc])

    pate_df = pd.DataFrame(pate_results, columns=["Epsilon", "Accuracy"])
    st.dataframe(pate_df)

    fig_priv, ax_priv = plt.subplots(figsize=(7,5))
    ax_priv.plot(pate_df["Epsilon"], pate_df["Accuracy"], marker="o", color="purple")
    ax_priv.set_title("Privacy–Utility Tradeoff (PATE)")
    ax_priv.set_xlabel("Privacy Level (ε)")
    ax_priv.set_ylabel("Student Accuracy")
    ax_priv.set_ylim(0, 1)
    st.pyplot(fig_priv)

    best_eps = pate_df.loc[pate_df["Accuracy"].idxmax(), "Epsilon"]
    scale = 1 / best_eps
    noisy_votes_best = teacher_votes + rng.laplace(0, scale, teacher_votes.shape)
    noisy_labels_best = unique_classes[np.argmax(noisy_votes_best, axis=1)]

    student_model = DecisionTreeClassifier(max_depth=8, random_state=777)
    student_model.fit(X_public, noisy_labels_best)
    rf_preds = student_model.predict(X_test)

    rf_acc = accuracy_score(y_test, rf_preds)
    rf_prec = precision_score(y_test, rf_preds, average="weighted")
    rf_rec = recall_score(y_test, rf_preds, average="weighted")
    rf_f1 = f1_score(y_test, rf_preds, average="weighted")

    st.success(f"**Student Accuracy (ε={best_eps}): {rf_acc*100:.2f}%**")

    class KNN:
        def __init__(self, k=6):
            self.k = k
        def fit(self, X, y):
            self.X_train = X
            self.y_train = y
        def euclidean_distance(self, x1, x2):
            return np.sqrt(np.sum((x1 - x2)**2))
        def predict_point(self, x):
            distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_labels = [self.y_train[i] for i in k_indices]
            vals, counts = np.unique(k_labels, return_counts=True)
            return vals[np.argmax(counts)]
        def predict(self, X):
            return np.array([self.predict_point(x) for x in X])

    knn = KNN(k=6)
    knn.fit(X_train, y_train)
    knn_preds = knn.predict(X_test)

    knn_acc = accuracy_score(y_test, knn_preds)
    knn_prec = precision_score(y_test, knn_preds, average="weighted")
    knn_rec = recall_score(y_test, knn_preds, average="weighted")
    knn_f1 = f1_score(y_test, knn_preds, average="weighted")

    st.success(f"**KNN Accuracy (k=6): {knn_acc*100:.2f}%**")

    st.header("Model Performance Comparison")

    comparison = pd.DataFrame({
        "Model": ["Private Decision Tree (PATE)", "K-Nearest Neighbors"],
        "Accuracy": [rf_acc, knn_acc],
        "Precision": [rf_prec, knn_prec],
        "Recall": [rf_rec, knn_rec],
        "F1-Score": [rf_f1, knn_f1]
    })
    st.dataframe(comparison)

    fig3, ax3 = plt.subplots(figsize=(8,5))
    sns.barplot(data=comparison.melt(id_vars="Model", var_name="Metric", value_name="Score"),
                x="Metric", y="Score", hue="Model", palette="Set2", ax=ax3)
    ax3.set_ylim(0,1)
    ax3.set_title("Model Performance Comparison (Private DT vs KNN)")
    st.pyplot(fig3)

    st.header("Fairness Analysis")
    classes = np.unique(y_test)
    rf_accs, knn_accs = [], []
    for cls in classes:
        idx = (y_test == cls)
        rf_accs.append([cls, accuracy_score(y_test[idx], rf_preds[idx])])
        knn_accs.append([cls, accuracy_score(y_test[idx], knn_preds[idx])])
    rf_df = pd.DataFrame(rf_accs, columns=["Class", "Accuracy"])
    knn_df = pd.DataFrame(knn_accs, columns=["Class", "Accuracy"])
    rf_var = rf_df["Accuracy"].var()
    knn_var = knn_df["Accuracy"].var()

    fig4, axes = plt.subplots(1,2,figsize=(14,5))
    sns.barplot(data=rf_df, x="Class", y="Accuracy", ax=axes[0], palette="Purples")
    axes[0].set_title("Private Decision Tree (PATE) Fairness")
    sns.barplot(data=knn_df, x="Class", y="Accuracy", ax=axes[1], palette="Greens")
    axes[1].set_title("KNN Fairness")
    for a in axes: a.tick_params(axis='x', rotation=90)
    plt.tight_layout()
    st.pyplot(fig4)

    if rf_var < knn_var:
        st.success(f"PATE Decision Tree is FAIRER (variance {rf_var:.4f} < {knn_var:.4f})")
    elif rf_var > knn_var:
        st.success(f"KNN is FAIRER (variance {knn_var:.4f} < {rf_var:.4f})")
    else:
        st.info("Both models are equally fair.")

    st.header("Actual vs Predicted Comparison")
    comparison_df = pd.DataFrame({
        "Actual": y_test,
        "PATE Decision Tree": rf_preds,
        "KNN Prediction": knn_preds
    })

    fig5, axes = plt.subplots(1,2,figsize=(14,6),sharey=True)
    sns.scatterplot(data=comparison_df, x="Actual", y="PATE Decision Tree", color="plum", alpha=0.7, ax=axes[0])
    axes[0].plot(comparison_df["Actual"], comparison_df["Actual"], color='gray', linestyle='--')
    axes[0].set_title("Private Decision Tree (PATE)")
    sns.scatterplot(data=comparison_df, x="Actual", y="KNN Prediction", color="lightgreen", alpha=0.7, ax=axes[1])
    axes[1].plot(comparison_df["Actual"], comparison_df["Actual"], color='gray', linestyle='--')
    axes[1].set_title("KNN")
    for a in axes: a.tick_params(axis='x', rotation=90)
    plt.tight_layout()
    st.pyplot(fig5)

else:
    st.warning("Please upload a CSV file")
