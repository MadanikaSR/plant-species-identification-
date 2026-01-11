# 🌿 Plant Species Identification Using Leaf Dataset  
### Decision Tree (PATE Differential Privacy) vs K-Nearest Neighbors

This project presents an **interactive Streamlit web application** for automated **plant species classification** using numerical leaf features.  
It compares a **privacy-preserving Decision Tree model using PATE (Private Aggregation of Teacher Ensembles)** with a **custom-implemented K-Nearest Neighbors (KNN)** classifier.

---

## 📌 Features

- 📊 **Exploratory Data Visualization**
  - Histograms with KDE
  - Boxplots before and after normalization

- 🔄 **Data Preprocessing**
  - Skewness detection
  - Quantile Transformation for normalization

- 🔐 **Privacy-Preserving Machine Learning**
  - PATE framework using multiple teacher models
  - Laplace noise injection
  - Privacy–utility tradeoff visualization (ε vs accuracy)

- 🤖 **Model Comparison**
  - Private Decision Tree (PATE)
  - Custom K-Nearest Neighbors (from scratch)

- ⚖️ **Fairness Analysis**
  - Class-wise accuracy
  - Variance-based fairness comparison

- 📈 **Performance Metrics**
  - Accuracy
  - Precision
  - Recall
  - F1-score

- 📉 **Visualization**
  - Model comparison bar charts
  - Actual vs predicted scatter plots

---

## 🧠 Models Used

### 1. Private Decision Tree (PATE)
- Multiple teacher decision trees
- Student model trained on noisy aggregated labels
- Differential privacy controlled via **epsilon (ε)**

### 2. K-Nearest Neighbors (KNN)
- Custom implementation (no sklearn KNN)
- Euclidean distance
- Majority voting

---

## 📊 Dataset

This project uses the **UCI “Leaf” Dataset**, introduced by  
**Pedro F. B. Silva, André R. S. Marçal, and Rubim Almeida da Silva (February 2014)**.

The dataset contains numerical leaf features used for **plant species classification** and is publicly available from the **UCI Machine Learning Repository**.

---

## 🚀 How to Run the App
1️⃣ Clone the Repository

2️⃣ Install Dependencies
bash
Copy code
pip install -r requirements.txt

3️⃣ Run Streamlit
bash
Copy code
streamlit run app.py
